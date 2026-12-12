use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use crate::board::Move;

pub const BOUND_NONE: u8 = 0;
pub const BOUND_EXACT: u8 = 1;
pub const BOUND_LOWER: u8 = 2;
pub const BOUND_UPPER: u8 = 3;

pub const MATE_SCORE: i32 = 29_000;
pub const MATE_BOUND: i32 = 28_000;

struct TTEntry {
    key_xor_data: AtomicU64,
    data: AtomicU64,
}

impl TTEntry {
    fn new() -> Self {
        Self {
            key_xor_data: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

#[derive(Copy, Clone)]
pub struct TTProbe {
    pub best_move: Move,
    pub score: i32,
    pub depth: u8,
    pub bound: u8,
}

pub struct TranspositionTable {
    entries: Vec<TTEntry>,
    mask: usize,
    generation: AtomicU8,
}

impl TranspositionTable {
    pub fn new(mb: usize) -> Self {
        let bytes = mb.max(1) * 1024 * 1024;
        let entry_size = std::mem::size_of::<TTEntry>();
        let raw_count = (bytes / entry_size).max(1024);
        let count = if raw_count.is_power_of_two() {
            raw_count
        } else {
            (raw_count.next_power_of_two() >> 1).max(1024)
        };

        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(TTEntry::new());
        }

        Self {
            entries,
            mask: count - 1,
            generation: AtomicU8::new(1),
        }
    }

    pub fn clear(&self) {
        for e in &self.entries {
            e.key_xor_data.store(0, Ordering::Relaxed);
            e.data.store(0, Ordering::Relaxed);
        }
        self.generation.store(1, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let prev = self.generation.load(Ordering::Relaxed);
        let next = (prev.wrapping_add(1)) & 63;
        self.generation
            .store(if next == 0 { 1 } else { next }, Ordering::Relaxed);
    }

    #[inline(always)]
    fn score_to_tt(score: i32, ply: usize) -> i16 {
        let s = if score >= MATE_BOUND {
            score + ply as i32
        } else if score <= -MATE_BOUND {
            score - ply as i32
        } else {
            score
        };
        s.clamp(i16::MIN as i32, i16::MAX as i32) as i16
    }

    #[inline(always)]
    fn score_from_tt(score: i16, ply: usize) -> i32 {
        let s = score as i32;
        if s >= MATE_BOUND {
            s - ply as i32
        } else if s <= -MATE_BOUND {
            s + ply as i32
        } else {
            s
        }
    }

    #[inline(always)]
    fn pack(best_move: Move, score: i16, depth: u8, bound: u8, tt_gen: u8) -> u64 {
        (best_move.0 as u64)
            | ((score as u16 as u64) << 16)
            | ((depth as u64) << 32)
            | (((bound & 3) as u64) << 40)
            | (((tt_gen & 63) as u64) << 42)
    }

    #[inline(always)]
    fn unpack(data: u64) -> (Move, i16, u8, u8, u8) {
        let mv = Move((data & 0xFFFF) as u16);
        let score = ((data >> 16) & 0xFFFF) as u16 as i16;
        let depth = ((data >> 32) & 0xFF) as u8;
        let bound = ((data >> 40) & 3) as u8;
        let tt_gen = ((data >> 42) & 63) as u8;
        (mv, score, depth, bound, tt_gen)
    }

    #[inline(always)]
    pub fn probe(&self, key: u64, ply: usize) -> Option<TTProbe> {
        let idx = (key as usize) & self.mask;
        let entry = unsafe { self.entries.get_unchecked(idx) };
        let data = entry.data.load(Ordering::Relaxed);
        let kxd = entry.key_xor_data.load(Ordering::Relaxed);

        if (kxd ^ data) == key && data != 0 {
            let (best_move, raw_score, depth, bound, _) = Self::unpack(data);
            if bound != BOUND_NONE {
                return Some(TTProbe {
                    best_move,
                    score: Self::score_from_tt(raw_score, ply),
                    depth,
                    bound,
                });
            }
        }
        None
    }

    #[inline(always)]
    pub fn store(&self, key: u64, best_move: Move, score: i32, depth: u8, bound: u8, ply: usize) {
        let idx = (key as usize) & self.mask;
        let entry = unsafe { self.entries.get_unchecked(idx) };
        let cur_gen = self.generation.load(Ordering::Relaxed);

        let old_data = entry.data.load(Ordering::Relaxed);
        let old_kxd = entry.key_xor_data.load(Ordering::Relaxed);
        let same_key = (old_kxd ^ old_data) == key;

        let mut mv_to_store = best_move;
        if old_data != 0 {
            let (old_mv, _, old_depth, _, old_gen) = Self::unpack(old_data);
            if same_key && best_move == Move::NONE {
                mv_to_store = old_mv;
            }
            if same_key && bound != BOUND_EXACT && old_gen == cur_gen && depth + 2 < old_depth {
                return;
            }
        }

        let packed = Self::pack(
            mv_to_store,
            Self::score_to_tt(score, ply),
            depth,
            bound,
            cur_gen,
        );
        entry.key_xor_data.store(key ^ packed, Ordering::Relaxed);
        entry.data.store(packed, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let cur_gen = self.generation.load(Ordering::Relaxed);
        let sample = self.entries.len().min(1000);
        let mut used = 0;
        for i in 0..sample {
            let data = self.entries[i].data.load(Ordering::Relaxed);
            if data != 0 {
                let (_, _, _, bound, tt_gen) = Self::unpack(data);
                if bound != BOUND_NONE && tt_gen == cur_gen {
                    used += 1;
                }
            }
        }
        used
    }
}
