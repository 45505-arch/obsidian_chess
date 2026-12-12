use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::board::*;
use crate::eval::{evaluate, NnueNetwork, PawnHashTable};
use crate::movegen::generate_pseudo_legal;
use crate::tt::{
    TranspositionTable, BOUND_EXACT, BOUND_LOWER, BOUND_UPPER, MATE_BOUND, MATE_SCORE,
};

pub const MAX_PLY: usize = 128;
pub const INF: i32 = 30_000;

const SEE_VALUES: [i32; 7] = [100, 320, 330, 500, 900, 20_000, 0];
const MVV_LVA: [[i32; 6]; 6] = [
    [105, 104, 103, 102, 101, 100],
    [205, 204, 203, 202, 201, 200],
    [305, 304, 303, 302, 301, 300],
    [405, 404, 403, 402, 401, 400],
    [505, 504, 503, 502, 501, 500],
    [605, 604, 603, 602, 601, 600],
];

static LMR_TABLE: OnceLock<[[i32; 64]; 64]> = OnceLock::new();

pub fn init_lmr() {
    let _ = LMR_TABLE.get_or_init(|| {
        let mut t = [[0i32; 64]; 64];
        for d in 1..64 {
            for m in 1..64 {
                let r = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
                t[d][m] = r as i32;
            }
        }
        t
    });
}

#[inline(always)]
fn lmr_reduction(depth: i32, move_count: usize) -> i32 {
    let d = (depth as usize).min(63);
    let m = move_count.min(63);
    LMR_TABLE.get_or_init(|| [[1; 64]; 64])[d][m]
}

pub fn see(board: &Board, mv: Move) -> i32 {
    let from = mv.from();
    let to = mv.to();
    let mut gain = [0i32; 32];
    let mut d = 0usize;

    let moving_piece = match board.piece_at(from) {
        Some((_, p)) => p,
        None => return 0,
    };
    let captured_val = if mv.is_ep() {
        SEE_VALUES[PAWN]
    } else if let Some((_, cap_p)) = board.piece_at(to) {
        SEE_VALUES[cap_p]
    } else {
        0
    };
    let promo_bonus = if mv.is_promo() {
        SEE_VALUES[mv.promo_piece()] - SEE_VALUES[PAWN]
    } else {
        0
    };

    let mut piece_on_sq = if mv.is_promo() {
        mv.promo_piece()
    } else {
        moving_piece
    };
    gain[0] = captured_val + promo_bonus;

    let mut occ = board.occ[2] ^ (1u64 << from);
    if mv.is_ep() {
        let cap_sq = if board.side == WHITE { to - 8 } else { to + 8 };
        occ ^= 1u64 << cap_sq;
    }
    occ |= 1u64 << to;

    let mut side = board.side ^ 1;
    let mut attackers = board.attackers_to(to, occ) & occ;

    loop {
        let side_attackers = attackers & board.occ[side];
        if side_attackers == 0 {
            break;
        }
        let mut lva_sq = 64usize;
        let mut lva_piece = NONE_PIECE;
        for p in 0..6 {
            let bb = side_attackers & board.bb[side][p];
            if bb != 0 {
                lva_sq = bb.trailing_zeros() as usize;
                lva_piece = p;
                break;
            }
        }
        if lva_sq == 64 {
            break;
        }

        d += 1;
        if d >= 32 {
            break;
        }
        gain[d] = SEE_VALUES[piece_on_sq] - gain[d - 1];
        piece_on_sq = lva_piece;
        occ ^= 1u64 << lva_sq;
        attackers = board.attackers_to(to, occ) & occ;
        side ^= 1;
    }

    while d > 0 {
        d -= 1;
        gain[d] = -((-gain[d]).max(gain[d + 1]));
    }
    gain[0]
}

#[derive(Clone, Copy, Default)]
pub struct SearchLimits {
    pub depth: Option<u8>,
    pub movetime: Option<u64>,
    pub nodes: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub infinite: bool,
    pub soft_time_ms: u64,
    pub hard_time_ms: u64,
}

impl SearchLimits {
    pub fn prepare_time(&mut self, side: usize, fullmove: u16) {
        if self.infinite || self.depth.is_some() || self.nodes.is_some() {
            self.soft_time_ms = u64::MAX / 2;
            self.hard_time_ms = u64::MAX / 2;
            return;
        }
        if let Some(mt) = self.movetime {
            let safe = mt.saturating_sub(15).max(10);
            self.soft_time_ms = safe;
            self.hard_time_ms = safe;
            return;
        }
        let (time_left, inc) = if side == WHITE {
            (self.wtime.unwrap_or(10_000), self.winc.unwrap_or(0))
        } else {
            (self.btime.unwrap_or(10_000), self.binc.unwrap_or(0))
        };
        let moves_to_go = (40u64.saturating_sub((fullmove as u64).min(30))).max(15);
        let base = time_left / moves_to_go + (inc * 3) / 4;
        let max_safe = (time_left / 3).max(20).saturating_sub(20).max(10);
        self.soft_time_ms = base.min(max_safe).max(10);
        self.hard_time_ms = (base * 2).min(max_safe).max(self.soft_time_ms);
    }
}

struct SearchWorker {
    thread_id: usize,
    tt: Arc<TranspositionTable>,
    nnue: Option<Arc<NnueNetwork>>,
    pawn_tt: PawnHashTable,
    stop_flag: Arc<AtomicBool>,
    global_nodes: Arc<AtomicU64>,
    local_nodes: u64,
    start_time: Instant,
    limits: SearchLimits,
    aborted: bool,
    rep_history: Vec<u64>,
    killers: [[Move; 2]; MAX_PLY],
    countermoves: [[Move; 64]; 64],
    history: [[[i32; 64]; 64]; 2],
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
}

impl SearchWorker {
    fn new(
        thread_id: usize,
        tt: Arc<TranspositionTable>,
        nnue: Option<Arc<NnueNetwork>>,
        stop_flag: Arc<AtomicBool>,
        global_nodes: Arc<AtomicU64>,
        limits: SearchLimits,
        rep_history: Vec<u64>,
    ) -> Box<Self> {
        Box::new(Self {
            thread_id,
            tt,
            nnue,
            pawn_tt: PawnHashTable::new(),
            stop_flag,
            global_nodes,
            local_nodes: 0,
            start_time: Instant::now(),
            limits,
            aborted: false,
            rep_history,
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: [[Move::NONE; 64]; 64],
            history: [[[0; 64]; 64]; 2],
            pv_table: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
        })
    }

    #[inline(always)]
    fn check_limits(&mut self) {
        if (self.local_nodes & 2047) == 0 {
            if self.stop_flag.load(Ordering::Relaxed) {
                self.aborted = true;
                return;
            }
            if self.thread_id == 0 {
                if self.start_time.elapsed().as_millis() as u64 >= self.limits.hard_time_ms {
                    self.aborted = true;
                    self.stop_flag.store(true, Ordering::Relaxed);
                    return;
                }
                if let Some(max_nodes) = self.limits.nodes {
                    let total =
                        self.global_nodes.load(Ordering::Relaxed) + (self.local_nodes & 2047);
                    if total >= max_nodes {
                        self.aborted = true;
                        self.stop_flag.store(true, Ordering::Relaxed);
                    }
                }
            }
            self.global_nodes.fetch_add(2048, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    fn is_repetition(&self, hash: u64, halfmove: u8) -> bool {
        let len = self.rep_history.len();
        let lookback = (halfmove as usize).min(len);
        let start = len - lookback;
        let mut idx = len;
        while idx >= start + 2 {
            idx -= 2;
            if self.rep_history[idx] == hash {
                return true;
            }
        }
        false
    }

    #[inline(always)]
    fn score_move(&self, board: &Board, mv: Move, tt_move: Move, ply: usize, prev_move: Move) -> i32 {
        if mv == tt_move {
            return 1_000_000;
        }
        if mv.is_capture() {
            let victim = if mv.is_ep() {
                PAWN
            } else {
                board.piece_at(mv.to()).map(|(_, p)| p).unwrap_or(PAWN)
            };
            let attacker = board.piece_at(mv.from()).map(|(_, p)| p).unwrap_or(PAWN);
            let mvv_lva = MVV_LVA[victim][attacker];
            if see(board, mv) >= 0 {
                return 500_000 + mvv_lva;
            } else {
                return -100_000 + mvv_lva;
            }
        }
        if mv.is_promo() {
            return 450_000 + SEE_VALUES[mv.promo_piece()];
        }
        if mv == self.killers[ply][0] {
            return 400_000;
        }
        if mv == self.killers[ply][1] {
            return 390_000;
        }
        if prev_move != Move::NONE && mv == self.countermoves[prev_move.from()][prev_move.to()] {
            return 380_000;
        }
        self.history[board.side][mv.from()][mv.to()]
    }

    #[inline(always)]
    fn pick_next_move(moves: &mut [Move], scores: &mut [i32], start: usize) -> Move {
        let mut best_idx = start;
        let mut best_score = scores[start];
        for i in (start + 1)..moves.len() {
            if scores[i] > best_score {
                best_score = scores[i];
                best_idx = i;
            }
        }
        moves.swap(start, best_idx);
        scores.swap(start, best_idx);
        moves[start]
    }

    #[inline(always)]
    fn update_history(&mut self, side: usize, mv: Move, bonus: i32) {
        let entry = &mut self.history[side][mv.from()][mv.to()];
        let clamped = bonus.clamp(-16_000, 16_000);
        *entry += clamped - (*entry * clamped.abs()) / 32_768;
    }

    fn qsearch(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.local_nodes += 1;
        self.check_limits();
        if self.aborted {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(board, &mut self.pawn_tt, self.nnue.as_deref());
        }

        let stand_pat = evaluate(board, &mut self.pawn_tt, self.nnue.as_deref());
        if stand_pat >= beta {
            return beta;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }

        let mut list = generate_pseudo_legal(board, true);
        let len = list.len;
        let mut scores = [0i32; 256];
        for i in 0..len {
            let mv = list.moves[i];
            let victim = if mv.is_ep() {
                PAWN
            } else {
                board.piece_at(mv.to()).map(|(_, p)| p).unwrap_or(PAWN)
            };
            let attacker = board.piece_at(mv.from()).map(|(_, p)| p).unwrap_or(PAWN);
            scores[i] = MVV_LVA[victim][attacker]
                + if mv.is_promo() {
                    SEE_VALUES[mv.promo_piece()]
                } else {
                    0
                };
        }

        for i in 0..len {
            let mv = Self::pick_next_move(&mut list.moves[..len], &mut scores[..len], i);

            if !mv.is_promo() {
                let cap_val = if mv.is_ep() {
                    SEE_VALUES[PAWN]
                } else {
                    board
                        .piece_at(mv.to())
                        .map(|(_, p)| SEE_VALUES[p])
                        .unwrap_or(0)
                };
                if stand_pat + cap_val + 200 < alpha {
                    continue;
                }
                if see(board, mv) < 0 {
                    continue;
                }
            }

            if let Some(next) = board.make_move(mv) {
                let score = -self.qsearch(&next, -beta, -alpha, ply + 1);
                if self.aborted {
                    return 0;
                }
                if score >= beta {
                    return beta;
                }
                if score > alpha {
                    alpha = score;
                }
            }
        }

        alpha
    }

    fn pvs(
        &mut self,
        board: &Board,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
        prev_move: Move,
    ) -> i32 {
        self.pv_len[ply] = 0;
        self.local_nodes += 1;
        self.check_limits();
        if self.aborted {
            return 0;
        }

        let is_root = ply == 0;
        let is_pv = beta - alpha > 1;

        if !is_root {
            if board.halfmove >= 100 || self.is_repetition(board.hash, board.halfmove) {
                return 0;
            }
            if ply >= MAX_PLY - 1 {
                return evaluate(board, &mut self.pawn_tt, self.nnue.as_deref());
            }
            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let in_check = board.in_check(board.side);
        if in_check && ply < MAX_PLY - 2 {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(board, alpha, beta, ply);
        }

        let mut tt_move = Move::NONE;
        if let Some(hit) = self.tt.probe(board.hash, ply) {
            tt_move = hit.best_move;
            if !is_pv && hit.depth as i32 >= depth {
                match hit.bound {
                    BOUND_EXACT => return hit.score,
                    BOUND_LOWER if hit.score >= beta => return hit.score,
                    BOUND_UPPER if hit.score <= alpha => return hit.score,
                    _ => {}
                }
            }
        }

        let static_eval = if in_check {
            -INF
        } else {
            evaluate(board, &mut self.pawn_tt, self.nnue.as_deref())
        };

        if !is_pv && !in_check {
            if depth <= 6 && static_eval - 85 * depth >= beta && beta.abs() < MATE_BOUND {
                return static_eval;
            }

            if depth <= 2 && static_eval + 300 * depth <= alpha {
                let q = self.qsearch(board, alpha, beta, ply);
                if q <= alpha {
                    return q;
                }
            }

            if allow_null
                && depth >= 3
                && static_eval >= beta
                && board.has_non_pawn_material(board.side)
            {
                let r = 3 + depth / 6;
                let null_board = board.make_null_move();
                let score = -self.pvs(
                    &null_board,
                    depth - 1 - r,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    false,
                    Move::NONE,
                );
                if self.aborted {
                    return 0;
                }
                if score >= beta && score < MATE_BOUND {
                    return beta;
                }
            }
        }

        let mut list = generate_pseudo_legal(board, false);
        let len = list.len;
        let mut scores = [0i32; 256];
        for i in 0..len {
            scores[i] = self.score_move(board, list.moves[i], tt_move, ply, prev_move);
        }

        let orig_alpha = alpha;
        let mut best_move = Move::NONE;
        let mut best_score = -INF;
        let mut legal_moves = 0usize;
        let mut quiets_tried = [Move::NONE; 64];
        let mut quiets_count = 0usize;

        self.rep_history.push(board.hash);

        for i in 0..len {
            let mv = Self::pick_next_move(&mut list.moves[..len], &mut scores[..len], i);
            let is_quiet = !mv.is_capture() && !mv.is_promo();

            if !is_pv
                && !in_check
                && legal_moves > 0
                && depth <= 3
                && is_quiet
                && static_eval + 120 * depth <= alpha
            {
                continue;
            }

            let next = match board.make_move(mv) {
                Some(b) => b,
                None => continue,
            };

            legal_moves += 1;
            let gives_check = next.in_check(next.side);
            let score;

            if legal_moves == 1 {
                score = -self.pvs(&next, depth - 1, -beta, -alpha, ply + 1, true, mv);
            } else {
                let mut reduction = 0;
                if depth >= 3 && legal_moves >= 4 && is_quiet && !in_check && !gives_check {
                    reduction = lmr_reduction(depth, legal_moves);
                    if !is_pv {
                        reduction += 1;
                    }
                    reduction = reduction.clamp(0, depth - 2);
                }

                let mut s = -self.pvs(
                    &next,
                    depth - 1 - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                    mv,
                );

                if s > alpha && reduction > 0 {
                    s = -self.pvs(&next, depth - 1, -alpha - 1, -alpha, ply + 1, true, mv);
                }

                if s > alpha && s < beta {
                    s = -self.pvs(&next, depth - 1, -beta, -alpha, ply + 1, true, mv);
                }
                score = s;
            }

            if self.aborted {
                self.rep_history.pop();
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;

                    self.pv_table[ply][0] = mv;
                    let child_len = self.pv_len[ply + 1].min(MAX_PLY - ply - 2);
                    for j in 0..child_len {
                        self.pv_table[ply][j + 1] = self.pv_table[ply + 1][j];
                    }
                    self.pv_len[ply] = child_len + 1;

                    if alpha >= beta {
                        if is_quiet {
                            if mv != self.killers[ply][0] {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            if prev_move != Move::NONE {
                                self.countermoves[prev_move.from()][prev_move.to()] = mv;
                            }
                            let bonus = depth * depth * 16;
                            self.update_history(board.side, mv, bonus);
                            for k in 0..quiets_count {
                                self.update_history(board.side, quiets_tried[k], -bonus);
                            }
                        }
                        break;
                    }
                }
            }

            if is_quiet && quiets_count < 64 {
                quiets_tried[quiets_count] = mv;
                quiets_count += 1;
            }
        }

        self.rep_history.pop();

        if legal_moves == 0 {
            return if in_check { -MATE_SCORE + ply as i32 } else { 0 };
        }

        let bound = if best_score >= beta {
            BOUND_LOWER
        } else if best_score > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        self.tt
            .store(board.hash, best_move, best_score, depth as u8, bound, ply);

        best_score
    }

    fn iterative_deepening(&mut self, root: &Board) -> Move {
        let max_depth = self.limits.depth.unwrap_or(64).min(64);
        let mut best_move = Move::NONE;
        let mut prev_score = 0i32;
        let mut stable_count = 0u32;

        let root_list = generate_pseudo_legal(root, false);
        let mut legal_root_moves = 0usize;
        for &mv in root_list.as_slice() {
            if root.make_move(mv).is_some() {
                if best_move == Move::NONE {
                    best_move = mv;
                }
                legal_root_moves += 1;
            }
        }
        if legal_root_moves <= 1 && self.thread_id == 0 && !self.limits.infinite {
            return best_move;
        }

        let start_d = if self.thread_id == 0 {
            1
        } else {
            1 + (self.thread_id as u8 % 2)
        };

        for depth in start_d..=max_depth {
            let mut delta = 25;
            let mut alpha = -INF;
            let mut beta = INF;

            if depth >= 5 {
                alpha = (prev_score - delta).max(-INF);
                beta = (prev_score + delta).min(INF);
            }

            let score = loop {
                let s = self.pvs(root, depth as i32, alpha, beta, 0, true, Move::NONE);
                if self.aborted {
                    break s;
                }
                if s <= alpha {
                    alpha = (alpha - delta).max(-INF);
                    delta *= 2;
                } else if s >= beta {
                    beta = (beta + delta).min(INF);
                    delta *= 2;
                } else {
                    break s;
                }
            };

            if self.aborted {
                break;
            }

            if self.pv_len[0] > 0 {
                let iter_best = self.pv_table[0][0];
                if iter_best == best_move {
                    stable_count += 1;
                } else {
                    stable_count = 0;
                    best_move = iter_best;
                }
            }

            let score_drop = prev_score - score;
            prev_score = score;

            if self.thread_id == 0 {
                let elapsed_ms = self.start_time.elapsed().as_millis().max(1) as u64;
                let total_nodes =
                    self.global_nodes.load(Ordering::Relaxed) + (self.local_nodes & 2047);
                let nps = (total_nodes * 1000) / elapsed_ms;
                let hashfull = self.tt.hashfull();

                let score_str = if score.abs() >= MATE_BOUND {
                    let plies = MATE_SCORE - score.abs();
                    let mate_moves = (plies + 1) / 2;
                    if score > 0 {
                        format!("mate {mate_moves}")
                    } else {
                        format!("mate -{mate_moves}")
                    }
                } else {
                    format!("cp {score}")
                };

                let mut pv_str = String::new();
                for i in 0..self.pv_len[0] {
                    if i > 0 {
                        pv_str.push(' ');
                    }
                    pv_str.push_str(&self.pv_table[0][i].to_uci());
                }

                println!(
                    "info depth {depth} score {score_str} nodes {total_nodes} nps {nps} hashfull {hashfull} time {elapsed_ms} pv {pv_str}"
                );

                let mut soft_limit = self.limits.soft_time_ms;
                if stable_count >= 4 {
                    soft_limit = (soft_limit * 65) / 100;
                } else if score_drop > 40 {
                    soft_limit = ((soft_limit * 145) / 100).min(self.limits.hard_time_ms);
                }

                if elapsed_ms >= soft_limit {
                    self.stop_flag.store(true, Ordering::Relaxed);
                    break;
                }
            }
        }

        best_move
    }
}

pub fn start_search(
    board: Board,
    rep_history: Vec<u64>,
    tt: Arc<TranspositionTable>,
    nnue: Option<Arc<NnueNetwork>>,
    mut limits: SearchLimits,
    threads: usize,
    stop_flag: Arc<AtomicBool>,
) -> Move {
    tt.new_search();
    limits.prepare_time(board.side, board.fullmove);

    let global_nodes = Arc::new(AtomicU64::new(0));
    let num_threads = threads.max(1);
    let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));

    for tid in 1..num_threads {
        let tt_c = Arc::clone(&tt);
        let nnue_c = nnue.clone();
        let stop_c = Arc::clone(&stop_flag);
        let nodes_c = Arc::clone(&global_nodes);
        let hist_c = rep_history.clone();

        let builder = std::thread::Builder::new()
            .name(format!("smp-{tid}"))
            .stack_size(8 * 1024 * 1024);

        if let Ok(handle) = builder.spawn(move || {
            let mut worker =
                SearchWorker::new(tid, tt_c, nnue_c, stop_c, nodes_c, limits, hist_c);
            let _ = worker.iterative_deepening(&board);
        }) {
            handles.push(handle);
        }
    }

    let mut main_worker = SearchWorker::new(
        0,
        tt,
        nnue,
        Arc::clone(&stop_flag),
        global_nodes,
        limits,
        rep_history,
    );
    let best_move = main_worker.iterative_deepening(&board);

    stop_flag.store(true, Ordering::SeqCst);
    for h in handles {
        let _ = h.join();
    }

    best_move
}
