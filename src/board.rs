use std::sync::OnceLock;
use crate::magic;
use crate::movegen;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NONE_PIECE: usize = 6;
pub const EMPTY_SQ: u8 = 12;

pub const FLAG_QUIET: u16 = 0;
pub const FLAG_DOUBLE_PUSH: u16 = 1;
pub const FLAG_KING_CASTLE: u16 = 2;
pub const FLAG_QUEEN_CASTLE: u16 = 3;
pub const FLAG_CAPTURE: u16 = 4;
pub const FLAG_EP: u16 = 5;
pub const FLAG_PROMO_N: u16 = 8;
pub const FLAG_PROMO_B: u16 = 9;
pub const FLAG_PROMO_R: u16 = 10;
pub const FLAG_PROMO_Q: u16 = 11;
pub const FLAG_CAP_PROMO_N: u16 = 12;
pub const FLAG_CAP_PROMO_B: u16 = 13;
pub const FLAG_CAP_PROMO_R: u16 = 14;
pub const FLAG_CAP_PROMO_Q: u16 = 15;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const CASTLING_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] = 15 & !2;
    m[4] = 15 & !3;
    m[7] = 15 & !1;
    m[56] = 15 & !8;
    m[60] = 15 & !12;
    m[63] = 15 & !4;
    m
};

#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: usize, to: usize, flags: u16) -> Self {
        Move((from as u16) | ((to as u16) << 6) | (flags << 12))
    }

    #[inline(always)]
    pub const fn from(self) -> usize {
        (self.0 & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn to(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline(always)]
    pub const fn flags(self) -> u16 {
        self.0 >> 12
    }

    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        (self.flags() & 4) != 0
    }

    #[inline(always)]
    pub const fn is_promo(self) -> bool {
        (self.flags() & 8) != 0
    }

    #[inline(always)]
    pub const fn promo_piece(self) -> usize {
        ((self.flags() & 3) + 1) as usize
    }

    #[inline(always)]
    pub const fn is_ep(self) -> bool {
        self.flags() == FLAG_EP
    }

    #[inline(always)]
    pub const fn is_double_push(self) -> bool {
        self.flags() == FLAG_DOUBLE_PUSH
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub const fn is_castle(self) -> bool {
        let f = self.flags();
        f == FLAG_KING_CASTLE || f == FLAG_QUEEN_CASTLE
    }

    pub fn to_uci(self) -> String {
        if self == Move::NONE {
            return "0000".to_string();
        }
        let f_file = (b'a' + (self.from() % 8) as u8) as char;
        let f_rank = (b'1' + (self.from() / 8) as u8) as char;
        let t_file = (b'a' + (self.to() % 8) as u8) as char;
        let t_rank = (b'1' + (self.to() / 8) as u8) as char;
        let mut s = format!("{f_file}{f_rank}{t_file}{t_rank}");
        if self.is_promo() {
            let p = match self.promo_piece() {
                KNIGHT => 'n',
                BISHOP => 'b',
                ROOK => 'r',
                QUEEN => 'q',
                _ => 'q',
            };
            s.push(p);
        }
        s
    }
}

struct ZobristKeys {
    piece: [[[u64; 64]; 6]; 2],
    side: u64,
    castling: [u64; 16],
    ep: [u64; 65],
}

static ZOBRIST: OnceLock<ZobristKeys> = OnceLock::new();

fn build_zobrist() -> ZobristKeys {
    let mut state: u64 = 0xCAFE_BABE_DEAD_BEEF;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut piece = [[[0u64; 64]; 6]; 2];
    for c in 0..2 {
        for p in 0..6 {
            for sq in 0..64 {
                piece[c][p][sq] = next_u64();
            }
        }
    }
    let side = next_u64();
    let mut castling = [0u64; 16];
    for i in 0..16 {
        castling[i] = next_u64();
    }
    let mut ep = [0u64; 65];
    for i in 0..64 {
        ep[i] = next_u64();
    }
    ZobristKeys {
        piece,
        side,
        castling,
        ep,
    }
}

pub fn init_zobrist() {
    let _ = ZOBRIST.get_or_init(build_zobrist);
}

#[inline(always)]
fn zobrist() -> &'static ZobristKeys {
    ZOBRIST.get_or_init(build_zobrist)
}

#[derive(Copy, Clone)]
pub struct Board {
    pub bb: [[u64; 6]; 2],
    pub occ: [u64; 3],
    pub mailbox: [u8; 64],
    pub side: usize,
    pub castling: u8,
    pub ep_sq: u8,
    pub halfmove: u8,
    pub fullmove: u16,
    pub hash: u64,
    pub pawn_hash: u64,
}

impl Board {
    pub fn empty() -> Self {
        Self {
            bb: [[0; 6]; 2],
            occ: [0; 3],
            mailbox: [EMPTY_SQ; 64],
            side: WHITE,
            castling: 0,
            ep_sq: 64,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_hash: 0,
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(STARTPOS_FEN).expect("Invalid startpos FEN")
    }

    #[inline(always)]
    fn add_piece(&mut self, color: usize, piece: usize, sq: usize) {
        let bit = 1u64 << sq;
        self.bb[color][piece] |= bit;
        self.occ[color] |= bit;
        self.occ[2] |= bit;
        self.mailbox[sq] = (color * 6 + piece) as u8;
        let k = zobrist().piece[color][piece][sq];
        self.hash ^= k;
        if piece == PAWN {
            self.pawn_hash ^= k;
        }
    }

    #[inline(always)]
    fn remove_piece(&mut self, color: usize, piece: usize, sq: usize) {
        let bit = 1u64 << sq;
        self.bb[color][piece] &= !bit;
        self.occ[color] &= !bit;
        self.occ[2] &= !bit;
        self.mailbox[sq] = EMPTY_SQ;
        let k = zobrist().piece[color][piece][sq];
        self.hash ^= k;
        if piece == PAWN {
            self.pawn_hash ^= k;
        }
    }

    #[inline(always)]
    pub fn piece_at(&self, sq: usize) -> Option<(usize, usize)> {
        let v = self.mailbox[sq];
        if v == EMPTY_SQ {
            None
        } else {
            Some(((v / 6) as usize, (v % 6) as usize))
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut board = Self::empty();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN must have at least 4 fields".into());
        }

        let mut rank: isize = 7;
        let mut file: isize = 0;
        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += (ch as u8 - b'0') as isize;
                }
                _ => {
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err("FEN piece placement out of bounds".into());
                    }
                    let (color, piece) = match ch {
                        'P' => (WHITE, PAWN),
                        'N' => (WHITE, KNIGHT),
                        'B' => (WHITE, BISHOP),
                        'R' => (WHITE, ROOK),
                        'Q' => (WHITE, QUEEN),
                        'K' => (WHITE, KING),
                        'p' => (BLACK, PAWN),
                        'n' => (BLACK, KNIGHT),
                        'b' => (BLACK, BISHOP),
                        'r' => (BLACK, ROOK),
                        'q' => (BLACK, QUEEN),
                        'k' => (BLACK, KING),
                        _ => return Err(format!("Unknown FEN char: {ch}")),
                    };
                    board.add_piece(color, piece, (rank * 8 + file) as usize);
                    file += 1;
                }
            }
        }

        board.side = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            _ => return Err("Invalid side to move".into()),
        };
        if board.side == BLACK {
            board.hash ^= zobrist().side;
        }

        for ch in parts[2].chars() {
            match ch {
                'K' => board.castling |= 1,
                'Q' => board.castling |= 2,
                'k' => board.castling |= 4,
                'q' => board.castling |= 8,
                '-' => {}
                _ => {}
            }
        }
        board.hash ^= zobrist().castling[board.castling as usize];

        if parts[3] != "-" && parts[3].len() == 2 {
            let bytes = parts[3].as_bytes();
            let f = bytes[0].wrapping_sub(b'a');
            let r = bytes[1].wrapping_sub(b'1');
            if f < 8 && r < 8 {
                board.ep_sq = r * 8 + f;
                board.hash ^= zobrist().ep[board.ep_sq as usize];
            }
        }

        board.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        board.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        Ok(board)
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: usize, by_side: usize) -> bool {
        if (magic::pawn_attacks(by_side ^ 1, sq) & self.bb[by_side][PAWN]) != 0 {
            return true;
        }
        if (magic::knight_attacks(sq) & self.bb[by_side][KNIGHT]) != 0 {
            return true;
        }
        if (magic::king_attacks(sq) & self.bb[by_side][KING]) != 0 {
            return true;
        }
        let diag = self.bb[by_side][BISHOP] | self.bb[by_side][QUEEN];
        if (magic::bishop_attacks(sq, self.occ[2]) & diag) != 0 {
            return true;
        }
        let ortho = self.bb[by_side][ROOK] | self.bb[by_side][QUEEN];
        if (magic::rook_attacks(sq, self.occ[2]) & ortho) != 0 {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn in_check(&self, side: usize) -> bool {
        let king_bb = self.bb[side][KING];
        if king_bb == 0 {
            return false;
        }
        self.is_square_attacked(king_bb.trailing_zeros() as usize, side ^ 1)
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: usize, occ: u64) -> u64 {
        let knights = magic::knight_attacks(sq) & (self.bb[WHITE][KNIGHT] | self.bb[BLACK][KNIGHT]);
        let kings = magic::king_attacks(sq) & (self.bb[WHITE][KING] | self.bb[BLACK][KING]);
        let wpawns = magic::pawn_attacks(BLACK, sq) & self.bb[WHITE][PAWN];
        let bpawns = magic::pawn_attacks(WHITE, sq) & self.bb[BLACK][PAWN];
        let diag = self.bb[WHITE][BISHOP]
            | self.bb[BLACK][BISHOP]
            | self.bb[WHITE][QUEEN]
            | self.bb[BLACK][QUEEN];
        let ortho = self.bb[WHITE][ROOK]
            | self.bb[BLACK][ROOK]
            | self.bb[WHITE][QUEEN]
            | self.bb[BLACK][QUEEN];
        let bishops = magic::bishop_attacks(sq, occ) & diag;
        let rooks = magic::rook_attacks(sq, occ) & ortho;
        knights | kings | wpawns | bpawns | bishops | rooks
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, side: usize) -> bool {
        (self.bb[side][KNIGHT]
            | self.bb[side][BISHOP]
            | self.bb[side][ROOK]
            | self.bb[side][QUEEN])
            != 0
    }

    #[inline(always)]
    pub fn make_move(&self, mv: Move) -> Option<Self> {
        let mut b = *self;
        let z = zobrist();
        let us = b.side;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let flags = mv.flags();

        let moving_piece = (b.mailbox[from] % 6) as usize;

        b.hash ^= z.castling[b.castling as usize];
        if b.ep_sq < 64 {
            b.hash ^= z.ep[b.ep_sq as usize];
            b.ep_sq = 64;
        }
        b.halfmove = b.halfmove.saturating_add(1);

        b.remove_piece(us, moving_piece, from);

        if mv.is_ep() {
            let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
            b.remove_piece(them, PAWN, cap_sq);
            b.halfmove = 0;
        } else if mv.is_capture() {
            let cap_val = b.mailbox[to];
            if cap_val != EMPTY_SQ {
                b.remove_piece(them, (cap_val % 6) as usize, to);
            }
            b.halfmove = 0;
        }

        if mv.is_promo() {
            b.add_piece(us, mv.promo_piece(), to);
            b.halfmove = 0;
        } else {
            b.add_piece(us, moving_piece, to);
        }

        if moving_piece == PAWN {
            b.halfmove = 0;
            if mv.is_double_push() {
                b.ep_sq = if us == WHITE {
                    (from + 8) as u8
                } else {
                    (from - 8) as u8
                };
                b.hash ^= z.ep[b.ep_sq as usize];
            }
        } else if flags == FLAG_KING_CASTLE {
            let (rf, rt) = if us == WHITE { (7, 5) } else { (63, 61) };
            b.remove_piece(us, ROOK, rf);
            b.add_piece(us, ROOK, rt);
        } else if flags == FLAG_QUEEN_CASTLE {
            let (rf, rt) = if us == WHITE { (0, 3) } else { (56, 59) };
            b.remove_piece(us, ROOK, rf);
            b.add_piece(us, ROOK, rt);
        }

        b.castling &= CASTLING_MASK[from] & CASTLING_MASK[to];
        b.hash ^= z.castling[b.castling as usize];
        b.hash ^= z.side;
        b.side = them;
        if us == BLACK {
            b.fullmove += 1;
        }

        if b.in_check(us) {
            None
        } else {
            Some(b)
        }
    }

    #[inline(always)]
    pub fn make_null_move(&self) -> Self {
        let mut b = *self;
        let z = zobrist();
        if b.ep_sq < 64 {
            b.hash ^= z.ep[b.ep_sq as usize];
            b.ep_sq = 64;
        }
        b.side ^= 1;
        b.hash ^= z.side;
        b
    }

    pub fn parse_uci_move(&self, uci: &str) -> Option<Move> {
        let list = movegen::generate_pseudo_legal(self, false);
        for &mv in list.as_slice() {
            if mv.to_uci() == uci && self.make_move(mv).is_some() {
                return Some(mv);
            }
        }
        None
    }

    pub fn print_board(&self) {
        let chars = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k'];
        for r in (0..8).rev() {
            print!("{} | ", r + 1);
            for f in 0..8 {
                let v = self.mailbox[r * 8 + f];
                let ch = if v == EMPTY_SQ { '.' } else { chars[v as usize] };
                print!("{ch} ");
            }
            println!();
        }
        println!("  +-----------------");
        println!("    a b c d e f g h");
        println!(
            "Side: {} | Hash: {:016x} | Castling: {:04b}",
            if self.side == WHITE { "w" } else { "b" },
            self.hash,
            self.castling
        );
    }
}
