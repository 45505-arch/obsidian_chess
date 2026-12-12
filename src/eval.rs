use std::fs::File;
use std::io::{self, Read};
use crate::board::*;
use crate::magic::pop_lsb;

pub const NNUE_INPUTS: usize = 768;
pub const NNUE_HIDDEN: usize = 256;
const NNUE_QA: i16 = 255;
const NNUE_QB: i32 = 64;
const NNUE_SCALE: i32 = 400;

pub struct NnueNetwork {
    pub ft_weights: Vec<i16>,
    pub ft_biases: [i16; NNUE_HIDDEN],
    pub out_weights: [i16; NNUE_HIDDEN * 2],
    pub out_bias: i16,
}

impl NnueNetwork {
    pub fn from_file(path: &str) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf)?;

        let expected_i16s = NNUE_INPUTS * NNUE_HIDDEN + NNUE_HIDDEN + NNUE_HIDDEN * 2 + 1;
        if buf.len() < expected_i16s * 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "NNUE weight file size mismatch",
            ));
        }

        let mut offset = 0usize;
        let mut read_i16 = || -> i16 {
            let v = i16::from_le_bytes([buf[offset], buf[offset + 1]]);
            offset += 2;
            v
        };

        let mut ft_weights = Vec::with_capacity(NNUE_INPUTS * NNUE_HIDDEN);
        for _ in 0..(NNUE_INPUTS * NNUE_HIDDEN) {
            ft_weights.push(read_i16());
        }
        let mut ft_biases = [0i16; NNUE_HIDDEN];
        for b in &mut ft_biases {
            *b = read_i16();
        }
        let mut out_weights = [0i16; NNUE_HIDDEN * 2];
        for w in &mut out_weights {
            *w = read_i16();
        }
        let out_bias = read_i16();

        Ok(Self {
            ft_weights,
            ft_biases,
            out_weights,
            out_bias,
        })
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct NnueAccumulator {
    pub vals: [[i16; NNUE_HIDDEN]; 2],
}

impl NnueAccumulator {
    #[inline(always)]
    pub fn feature_index(persp: usize, color: usize, piece: usize, sq: usize) -> usize {
        let rel_color = color ^ persp;
        let rel_sq = if persp == WHITE { sq } else { sq ^ 56 };
        rel_color * 384 + piece * 64 + rel_sq
    }

    pub fn refresh(board: &Board, net: &NnueNetwork) -> Self {
        let mut acc = Self {
            vals: [net.ft_biases, net.ft_biases],
        };
        for c in 0..2 {
            for p in 0..6 {
                let mut bb = board.bb[c][p];
                while bb != 0 {
                    let sq = pop_lsb(&mut bb);
                    acc.add_feature(WHITE, Self::feature_index(WHITE, c, p, sq), net);
                    acc.add_feature(BLACK, Self::feature_index(BLACK, c, p, sq), net);
                }
            }
        }
        acc
    }

    #[inline(always)]
    pub fn add_feature(&mut self, persp: usize, feat_idx: usize, net: &NnueNetwork) {
        let base = feat_idx * NNUE_HIDDEN;
        let weights = &net.ft_weights[base..base + NNUE_HIDDEN];
        let acc = &mut self.vals[persp];
        for i in 0..NNUE_HIDDEN {
            acc[i] = acc[i].wrapping_add(weights[i]);
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn sub_feature(&mut self, persp: usize, feat_idx: usize, net: &NnueNetwork) {
        let base = feat_idx * NNUE_HIDDEN;
        let weights = &net.ft_weights[base..base + NNUE_HIDDEN];
        let acc = &mut self.vals[persp];
        for i in 0..NNUE_HIDDEN {
            acc[i] = acc[i].wrapping_sub(weights[i]);
        }
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub fn update_move(&mut self, prev: &Board, mv: Move, net: &NnueNetwork) {
        let us = prev.side;
        let them = us ^ 1;
        let from = mv.from();
        let to = mv.to();
        let piece = (prev.mailbox[from] % 6) as usize;

        for persp in 0..2 {
            self.sub_feature(persp, Self::feature_index(persp, us, piece, from), net);
            let placed = if mv.is_promo() { mv.promo_piece() } else { piece };
            self.add_feature(persp, Self::feature_index(persp, us, placed, to), net);

            if mv.is_ep() {
                let cap_sq = if us == WHITE { to - 8 } else { to + 8 };
                self.sub_feature(persp, Self::feature_index(persp, them, PAWN, cap_sq), net);
            } else if mv.is_capture() {
                let cap_v = prev.mailbox[to];
                if cap_v != EMPTY_SQ {
                    self.sub_feature(
                        persp,
                        Self::feature_index(persp, them, (cap_v % 6) as usize, to),
                        net,
                    );
                }
            } else if mv.flags() == FLAG_KING_CASTLE {
                let (rf, rt) = if us == WHITE { (7, 5) } else { (63, 61) };
                self.sub_feature(persp, Self::feature_index(persp, us, ROOK, rf), net);
                self.add_feature(persp, Self::feature_index(persp, us, ROOK, rt), net);
            } else if mv.flags() == FLAG_QUEEN_CASTLE {
                let (rf, rt) = if us == WHITE { (0, 3) } else { (56, 59) };
                self.sub_feature(persp, Self::feature_index(persp, us, ROOK, rf), net);
                self.add_feature(persp, Self::feature_index(persp, us, ROOK, rt), net);
            }
        }
    }

    #[allow(unreachable_code)]
    pub fn evaluate_simd(&self, side: usize, net: &NnueNetwork) -> i32 {
        let us = &self.vals[side];
        let them = &self.vals[side ^ 1];

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                return unsafe { eval_avx2(us, them, &net.out_weights, net.out_bias) };
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            return unsafe { eval_neon(us, them, &net.out_weights, net.out_bias) };
        }

        eval_scalar(us, them, &net.out_weights, net.out_bias)
    }
}

#[allow(dead_code)]
fn eval_scalar(
    us: &[i16; NNUE_HIDDEN],
    them: &[i16; NNUE_HIDDEN],
    weights: &[i16; NNUE_HIDDEN * 2],
    bias: i16,
) -> i32 {
    let mut sum: i64 = 0;
    for i in 0..NNUE_HIDDEN {
        let v = us[i].clamp(0, NNUE_QA) as i64;
        sum += v * v * weights[i] as i64;
    }
    for i in 0..NNUE_HIDDEN {
        let v = them[i].clamp(0, NNUE_QA) as i64;
        sum += v * v * weights[NNUE_HIDDEN + i] as i64;
    }
    let output = (sum / NNUE_QA as i64) + bias as i64;
    ((output * NNUE_SCALE as i64) / (NNUE_QA as i64 * NNUE_QB as i64)) as i32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_avx2(
    us: &[i16; NNUE_HIDDEN],
    them: &[i16; NNUE_HIDDEN],
    weights: &[i16; NNUE_HIDDEN * 2],
    bias: i16,
) -> i32 {
    use std::arch::x86_64::*;

    let zero = _mm256_setzero_si256();
    let max_v = _mm256_set1_epi16(NNUE_QA);
    let mut acc = _mm256_setzero_si256();

    let mut i = 0;
    while i < NNUE_HIDDEN {
        let v_us = _mm256_load_si256(us.as_ptr().add(i) as *const __m256i);
        let c_us = _mm256_max_epi16(_mm256_min_epi16(v_us, max_v), zero);
        let w_us = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
        let vw_us = _mm256_mullo_epi16(c_us, w_us);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(vw_us, c_us));

        let v_th = _mm256_load_si256(them.as_ptr().add(i) as *const __m256i);
        let c_th = _mm256_max_epi16(_mm256_min_epi16(v_th, max_v), zero);
        let w_th = _mm256_loadu_si256(weights.as_ptr().add(NNUE_HIDDEN + i) as *const __m256i);
        let vw_th = _mm256_mullo_epi16(c_th, w_th);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(vw_th, c_th));

        i += 16;
    }

    let high = _mm256_extracti128_si256::<1>(acc);
    let low = _mm256_castsi256_si128(acc);
    let sum128 = _mm_add_epi32(low, high);
    let shuf = _mm_shuffle_epi32::<0b01_00_11_10>(sum128);
    let sum64 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32::<0b00_00_00_01>(sum64);
    let total = _mm_cvtsi128_si32(_mm_add_epi32(sum64, shuf2)) as i64;

    let output = (total / NNUE_QA as i64) + bias as i64;
    ((output * NNUE_SCALE as i64) / (NNUE_QA as i64 * NNUE_QB as i64)) as i32
}

#[cfg(target_arch = "aarch64")]
unsafe fn eval_neon(
    us: &[i16; NNUE_HIDDEN],
    them: &[i16; NNUE_HIDDEN],
    weights: &[i16; NNUE_HIDDEN * 2],
    bias: i16,
) -> i32 {
    use std::arch::aarch64::*;

    let zero = vdupq_n_s16(0);
    let max_v = vdupq_n_s16(NNUE_QA);
    let mut acc = vdupq_n_s32(0);

    let mut i = 0;
    while i < NNUE_HIDDEN {
        let v_us = vld1q_s16(us.as_ptr().add(i));
        let c_us = vmaxq_s16(vminq_s16(v_us, max_v), zero);
        let w_us = vld1q_s16(weights.as_ptr().add(i));
        let vw_us = vmulq_s16(c_us, w_us);
        acc = vaddq_s32(acc, vmull_s16(vget_low_s16(vw_us), vget_low_s16(c_us)));
        acc = vaddq_s32(acc, vmull_high_s16(vw_us, c_us));

        let v_th = vld1q_s16(them.as_ptr().add(i));
        let c_th = vmaxq_s16(vminq_s16(v_th, max_v), zero);
        let w_th = vld1q_s16(weights.as_ptr().add(NNUE_HIDDEN + i));
        let vw_th = vmulq_s16(c_th, w_th);
        acc = vaddq_s32(acc, vmull_s16(vget_low_s16(vw_th), vget_low_s16(c_th)));
        acc = vaddq_s32(acc, vmull_high_s16(vw_th, c_th));

        i += 8;
    }

    let total = vaddvq_s32(acc) as i64;
    let output = (total / NNUE_QA as i64) + bias as i64;
    ((output * NNUE_SCALE as i64) / (NNUE_QA as i64 * NNUE_QB as i64)) as i32
}

const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];
const PHASE_INC: [i32; 6] = [0, 1, 1, 2, 4, 0];

const MG_PAWN_PST: [i32; 64] = [
      0,   0,   0,   0,   0,   0,  0,   0,
     98, 134,  61,  95,  68, 126, 34, -11,
     -6,   7,  26,  31,  65,  56, 25, -20,
    -14,  13,   6,  21,  23,  12, 17, -23,
    -27,  -2,  -5,  12,  17,   6, 10, -25,
    -26,  -4,  -4, -10,   3,   3, 33, -12,
    -35,  -1, -20, -23, -15,  24, 38, -22,
      0,   0,   0,   0,   0,   0,  0,   0,
];

const EG_PAWN_PST: [i32; 64] = [
      0,   0,   0,   0,   0,   0,  0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,  0,   0,
];

const MG_KNIGHT_PST: [i32; 64] = [
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
];

const EG_KNIGHT_PST: [i32; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
];

const MG_BISHOP_PST: [i32; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];

const EG_BISHOP_PST: [i32; 64] = [
    -14, -21, -11,  -8, -7,  -9, -17, -24,
     -8,  -4,   7, -12, -3, -13,  -4, -14,
      2,  -8,   0,  -1, -2,   6,   0,   4,
     -3,   9,  12,   9, 14,  10,   3,   2,
     -6,   3,  13,  19,  7,  10,  -3,  -9,
    -12,  -3,   8,  10, 13,   3,  -7, -15,
    -14, -18,  -7,  -1,  4,  -9, -15, -27,
    -23,  -9, -23,  -5, -9, -16,  -5, -17,
];

const MG_ROOK_PST: [i32; 64] = [
     32,  42,  32,  51, 63,  9,  31,  43,
     27,  32,  58,  62, 80, 67,  26,  44,
     -5,  19,  26,  36, 17, 45,  61,  16,
    -24, -11,   7,  26, 24, 35,  -8, -20,
    -36, -26, -12,  -1,  9, -7,   6, -23,
    -45, -25, -16, -17,  3,  0,  -5, -33,
    -44, -16, -20,  -9, -1, 11,  -6, -71,
    -19, -13,   1,  17, 16,  7, -37, -26,
];

const EG_ROOK_PST: [i32; 64] = [
    13, 10, 18, 15, 12,  12,   8,   5,
    11, 13, 13, 11, -3,   3,   8,   3,
     7,  7,  7,  5,  4,  -3,  -5,  -3,
     4,  3, 13,  1,  2,   1,  -1,   2,
     3,  5,  8,  4, -5,  -6,  -8, -11,
    -4,  0, -5, -1, -7, -12,  -8, -16,
    -6, -6,  0,  2, -9,  -9, -11,  -3,
    -9,  2,  3, -1, -5, -13,   4, -20,
];

const MG_QUEEN_PST: [i32; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];

const EG_QUEEN_PST: [i32; 64] = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
];

const MG_KING_PST: [i32; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];

const EG_KING_PST: [i32; 64] = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
];

const MG_PST: [&[i32; 64]; 6] = [
    &MG_PAWN_PST, &MG_KNIGHT_PST, &MG_BISHOP_PST, &MG_ROOK_PST, &MG_QUEEN_PST, &MG_KING_PST,
];
const EG_PST: [&[i32; 64]; 6] = [
    &EG_PAWN_PST, &EG_KNIGHT_PST, &EG_BISHOP_PST, &EG_ROOK_PST, &EG_QUEEN_PST, &EG_KING_PST,
];

const FILE_MASKS: [u64; 8] = [
    0x0101_0101_0101_0101,
    0x0202_0202_0202_0202,
    0x0404_0404_0404_0404,
    0x0808_0808_0808_0808,
    0x1010_1010_1010_1010,
    0x2020_2020_2020_2020,
    0x4040_4040_4040_4040,
    0x8080_8080_8080_8080,
];

const ADJACENT_FILES: [u64; 8] = [
    FILE_MASKS[1],
    FILE_MASKS[0] | FILE_MASKS[2],
    FILE_MASKS[1] | FILE_MASKS[3],
    FILE_MASKS[2] | FILE_MASKS[4],
    FILE_MASKS[3] | FILE_MASKS[5],
    FILE_MASKS[4] | FILE_MASKS[6],
    FILE_MASKS[5] | FILE_MASKS[7],
    FILE_MASKS[6],
];

const PASSED_BONUS_MG: [i32; 8] = [0, 5, 10, 20, 35, 60, 100, 0];
const PASSED_BONUS_EG: [i32; 8] = [0, 10, 20, 40, 75, 130, 210, 0];

const PAWN_TT_SIZE: usize = 16384;

#[derive(Clone, Copy, Default)]
struct PawnEntry {
    key: u64,
    mg: i16,
    eg: i16,
}

pub struct PawnHashTable {
    entries: Vec<PawnEntry>,
}

impl PawnHashTable {
    pub fn new() -> Self {
        Self {
            entries: vec![PawnEntry::default(); PAWN_TT_SIZE],
        }
    }

    pub fn eval_pawns(&mut self, board: &Board) -> (i32, i32) {
        let idx = (board.pawn_hash as usize) & (PAWN_TT_SIZE - 1);
        let entry = &self.entries[idx];
        if entry.key == board.pawn_hash && board.pawn_hash != 0 {
            return (entry.mg as i32, entry.eg as i32);
        }

        let mut mg = 0i32;
        let mut eg = 0i32;

        for color in 0..2 {
            let sign = if color == WHITE { 1 } else { -1 };
            let us_pawns = board.bb[color][PAWN];
            let them_pawns = board.bb[color ^ 1][PAWN];
            let mut bb = us_pawns;

            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let f = sq % 8;
                let r = sq / 8;
                let rel_r = if color == WHITE { r } else { 7 - r };

                if (us_pawns & FILE_MASKS[f]).count_ones() > 1 {
                    mg -= sign * 10;
                    eg -= sign * 18;
                }

                if (us_pawns & ADJACENT_FILES[f]) == 0 {
                    mg -= sign * 14;
                    eg -= sign * 16;
                }

                let front_mask = if color == WHITE {
                    if r < 7 { !0u64 << ((r + 1) * 8) } else { 0 }
                } else if r > 0 {
                    (1u64 << (r * 8)) - 1
                } else {
                    0
                };
                let span = (FILE_MASKS[f] | ADJACENT_FILES[f]) & front_mask;
                if (them_pawns & span) == 0 {
                    mg += sign * PASSED_BONUS_MG[rel_r];
                    eg += sign * PASSED_BONUS_EG[rel_r];
                }
            }
        }

        self.entries[idx] = PawnEntry {
            key: board.pawn_hash,
            mg: mg as i16,
            eg: eg as i16,
        };
        (mg, eg)
    }
}

pub fn evaluate(
    board: &Board,
    pawn_tt: &mut PawnHashTable,
    nnue: Option<&NnueNetwork>,
) -> i32 {
    if let Some(net) = nnue {
        let acc = NnueAccumulator::refresh(board, net);
        return acc.evaluate_simd(board.side, net);
    }

    let mut mg_score = 0i32;
    let mut eg_score = 0i32;
    let mut phase = 0i32;

    for color in 0..2 {
        let sign = if color == WHITE { 1 } else { -1 };
        let us_pawns = board.bb[color][PAWN];
        let all_pawns = board.bb[WHITE][PAWN] | board.bb[BLACK][PAWN];

        for piece in 0..6 {
            let mut bb = board.bb[color][piece];
            let count = bb.count_ones() as i32;
            phase += count * PHASE_INC[piece];

            if piece == BISHOP && count >= 2 {
                mg_score += sign * 30;
                eg_score += sign * 50;
            }

            while bb != 0 {
                let sq = pop_lsb(&mut bb);
                let pst_sq = if color == WHITE { sq ^ 56 } else { sq };
                mg_score += sign * (MG_VALUE[piece] + MG_PST[piece][pst_sq]);
                eg_score += sign * (EG_VALUE[piece] + EG_PST[piece][pst_sq]);

                if piece == ROOK {
                    let f = sq % 8;
                    if (all_pawns & FILE_MASKS[f]) == 0 {
                        mg_score += sign * 22;
                        eg_score += sign * 10;
                    } else if (us_pawns & FILE_MASKS[f]) == 0 {
                        mg_score += sign * 12;
                        eg_score += sign * 5;
                    }
                }
            }
        }

        if board.bb[color][KING] != 0 {
            let ksq = board.bb[color][KING].trailing_zeros() as usize;
            let kf = ksq % 8;
            let kr = ksq / 8;
            if (color == WHITE && kr <= 1) || (color == BLACK && kr >= 6) {
                let shield_rank = if color == WHITE { kr + 1 } else { kr - 1 };
                let shield_mask = (FILE_MASKS[kf] | ADJACENT_FILES[kf])
                    & (0xFFu64 << (shield_rank * 8));
                let shield_pawns = (us_pawns & shield_mask).count_ones() as i32;
                mg_score += sign * (shield_pawns * 14 - 20);
            }
        }
    }

    let (pawn_mg, pawn_eg) = pawn_tt.eval_pawns(board);
    mg_score += pawn_mg;
    eg_score += pawn_eg;

    let mg_phase = phase.min(24);
    let eg_phase = 24 - mg_phase;
    let mut score = (mg_score * mg_phase + eg_score * eg_phase) / 24;

    if board.side == BLACK {
        score = -score;
    }
    score + 12
}
