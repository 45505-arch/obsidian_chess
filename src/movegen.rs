use crate::board::*;
use crate::magic::{self, pop_lsb};

pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            moves: [Move::NONE; 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        unsafe {
            *self.moves.get_unchecked_mut(self.len) = mv;
        }
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: usize, to: usize, is_cap: bool) {
    if is_cap {
        list.push(Move::new(from, to, FLAG_CAP_PROMO_Q));
        list.push(Move::new(from, to, FLAG_CAP_PROMO_R));
        list.push(Move::new(from, to, FLAG_CAP_PROMO_B));
        list.push(Move::new(from, to, FLAG_CAP_PROMO_N));
    } else {
        list.push(Move::new(from, to, FLAG_PROMO_Q));
        list.push(Move::new(from, to, FLAG_PROMO_R));
        list.push(Move::new(from, to, FLAG_PROMO_B));
        list.push(Move::new(from, to, FLAG_PROMO_N));
    }
}

pub fn generate_pseudo_legal(board: &Board, captures_only: bool) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side;
    let them = us ^ 1;
    let occ_us = board.occ[us];
    let occ_them = board.occ[them];
    let occ_all = board.occ[2];
    let target_mask = if captures_only { occ_them } else { !occ_us };

    let mut pawns = board.bb[us][PAWN];
    while pawns != 0 {
        let from = pop_lsb(&mut pawns);
        let rank = from / 8;

        let push_to = if us == WHITE { from + 8 } else { from - 8 };
        let is_promo = (us == WHITE && rank == 6) || (us == BLACK && rank == 1);
        if (occ_all & (1u64 << push_to)) == 0 {
            if is_promo {
                push_promotions(&mut list, from, push_to, false);
            } else if !captures_only {
                list.push(Move::new(from, push_to, FLAG_QUIET));
                let is_start = (us == WHITE && rank == 1) || (us == BLACK && rank == 6);
                if is_start {
                    let double_to = if us == WHITE { from + 16 } else { from - 16 };
                    if (occ_all & (1u64 << double_to)) == 0 {
                        list.push(Move::new(from, double_to, FLAG_DOUBLE_PUSH));
                    }
                }
            }
        }

        let mut caps = magic::pawn_attacks(us, from) & occ_them;
        while caps != 0 {
            let to = pop_lsb(&mut caps);
            if is_promo {
                push_promotions(&mut list, from, to, true);
            } else {
                list.push(Move::new(from, to, FLAG_CAPTURE));
            }
        }
    }

    if board.ep_sq < 64 {
        let ep = board.ep_sq as usize;
        let mut ep_attackers = magic::pawn_attacks(them, ep) & board.bb[us][PAWN];
        while ep_attackers != 0 {
            let from = pop_lsb(&mut ep_attackers);
            list.push(Move::new(from, ep, FLAG_EP));
        }
    }

    let mut knights = board.bb[us][KNIGHT];
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = magic::knight_attacks(from) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    let mut bishops = board.bb[us][BISHOP];
    while bishops != 0 {
        let from = pop_lsb(&mut bishops);
        let mut att = magic::bishop_attacks(from, occ_all) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    let mut rooks = board.bb[us][ROOK];
    while rooks != 0 {
        let from = pop_lsb(&mut rooks);
        let mut att = magic::rook_attacks(from, occ_all) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    let mut queens = board.bb[us][QUEEN];
    while queens != 0 {
        let from = pop_lsb(&mut queens);
        let mut att = magic::queen_attacks(from, occ_all) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    let king_bb = board.bb[us][KING];
    if king_bb != 0 {
        let from = king_bb.trailing_zeros() as usize;
        let mut att = magic::king_attacks(from) & target_mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            let flag = if (occ_them & (1u64 << to)) != 0 {
                FLAG_CAPTURE
            } else {
                FLAG_QUIET
            };
            list.push(Move::new(from, to, flag));
        }

        if !captures_only {
            if us == WHITE {
                if (board.castling & 1) != 0
                    && (occ_all & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !board.is_square_attacked(4, BLACK)
                    && !board.is_square_attacked(5, BLACK)
                    && !board.is_square_attacked(6, BLACK)
                {
                    list.push(Move::new(4, 6, FLAG_KING_CASTLE));
                }
                if (board.castling & 2) != 0
                    && (occ_all & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !board.is_square_attacked(4, BLACK)
                    && !board.is_square_attacked(3, BLACK)
                    && !board.is_square_attacked(2, BLACK)
                {
                    list.push(Move::new(4, 2, FLAG_QUEEN_CASTLE));
                }
            } else {
                if (board.castling & 4) != 0
                    && (occ_all & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !board.is_square_attacked(60, WHITE)
                    && !board.is_square_attacked(61, WHITE)
                    && !board.is_square_attacked(62, WHITE)
                {
                    list.push(Move::new(60, 62, FLAG_KING_CASTLE));
                }
                if (board.castling & 8) != 0
                    && (occ_all & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !board.is_square_attacked(60, WHITE)
                    && !board.is_square_attacked(59, WHITE)
                    && !board.is_square_attacked(58, WHITE)
                {
                    list.push(Move::new(60, 58, FLAG_QUEEN_CASTLE));
                }
            }
        }
    }

    list
}

pub fn perft(board: &Board, depth: u8) -> u64 {
    if depth == 0 {
        return 1;
    }
    let list = generate_pseudo_legal(board, false);
    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        if let Some(next) = board.make_move(mv) {
            if depth == 1 {
                nodes += 1;
            } else {
                nodes += perft(&next, depth - 1);
            }
        }
    }
    nodes
}
