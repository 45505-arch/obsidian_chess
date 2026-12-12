use std::sync::OnceLock;

#[derive(Clone, Copy, Default)]
struct MagicEntry {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct AttackTables {
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
    rook_magics: [MagicEntry; 64],
    bishop_magics: [MagicEntry; 64],
    rook_table: Vec<u64>,
    bishop_table: Vec<u64>,
}

static TABLES: OnceLock<AttackTables> = OnceLock::new();

#[inline(always)]
pub fn pop_lsb(bb: &mut u64) -> usize {
    let sq = bb.trailing_zeros() as usize;
    *bb &= bb.wrapping_sub(1);
    sq
}

struct SplitMix64(u64);

impl SplitMix64 {
    #[inline(always)]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline(always)]
    fn sparse_u64(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

fn rook_mask(sq: usize) -> u64 {
    let r = sq / 8;
    let f = sq % 8;
    let mut mask = 0u64;
    for nr in (r + 1)..7 {
        mask |= 1u64 << (nr * 8 + f);
    }
    for nr in 1..r {
        mask |= 1u64 << (nr * 8 + f);
    }
    for nf in (f + 1)..7 {
        mask |= 1u64 << (r * 8 + nf);
    }
    for nf in 1..f {
        mask |= 1u64 << (r * 8 + nf);
    }
    mask
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq / 8) as isize;
    let f = (sq % 8) as isize;
    let mut mask = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while nr > 0 && nr < 7 && nf > 0 && nf < 7 {
            mask |= 1u64 << ((nr * 8 + nf) as usize);
            nr += dr;
            nf += df;
        }
    }
    mask
}

fn rook_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq / 8) as isize;
    let f = (sq % 8) as isize;
    let mut attacks = 0u64;
    for &(dr, df) in &[(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << ((nr * 8 + nf) as usize);
            attacks |= bit;
            if (occ & bit) != 0 {
                break;
            }
            nr += dr;
            nf += df;
        }
    }
    attacks
}

fn bishop_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq / 8) as isize;
    let f = (sq % 8) as isize;
    let mut attacks = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut nr = r + dr;
        let mut nf = f + df;
        while (0..8).contains(&nr) && (0..8).contains(&nf) {
            let bit = 1u64 << ((nr * 8 + nf) as usize);
            attacks |= bit;
            if (occ & bit) != 0 {
                break;
            }
            nr += dr;
            nf += df;
        }
    }
    attacks
}

fn find_magic_for_sq(
    sq: usize,
    is_rook: bool,
    rng: &mut SplitMix64,
    table: &mut Vec<u64>,
) -> MagicEntry {
    let mask = if is_rook { rook_mask(sq) } else { bishop_mask(sq) };
    let bits = mask.count_ones();
    let shift = 64 - bits;
    let size = 1usize << bits;

    let mut occupancies = Vec::with_capacity(size);
    let mut attacks = Vec::with_capacity(size);

    let mut subset = 0u64;
    loop {
        occupancies.push(subset);
        attacks.push(if is_rook {
            rook_attacks_slow(sq, subset)
        } else {
            bishop_attacks_slow(sq, subset)
        });
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }

    let mut used = vec![0u64; size];
    let mut epoch = vec![0u32; size];
    let mut cur_epoch = 0u32;

    loop {
        let magic = rng.sparse_u64();
        if ((mask.wrapping_mul(magic)) & 0xFF00_0000_0000_0000).count_ones() < 6 {
            continue;
        }
        cur_epoch = cur_epoch.wrapping_add(1);
        if cur_epoch == 0 {
            epoch.fill(0);
            cur_epoch = 1;
        }

        let mut fail = false;
        for i in 0..size {
            let idx = (occupancies[i].wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != cur_epoch {
                epoch[idx] = cur_epoch;
                used[idx] = attacks[i];
            } else if used[idx] != attacks[i] {
                fail = true;
                break;
            }
        }

        if !fail {
            let offset = table.len();
            table.resize(offset + size, 0);
            for i in 0..size {
                let idx = (occupancies[i].wrapping_mul(magic) >> shift) as usize;
                table[offset + idx] = attacks[i];
            }
            return MagicEntry {
                mask,
                magic,
                shift,
                offset,
            };
        }
    }
}

fn build_tables() -> AttackTables {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn = [[0u64; 64]; 2];

    for sq in 0..64 {
        let r = (sq / 8) as isize;
        let f = (sq % 8) as isize;

        for &(dr, df) in &[
            (2, 1), (2, -1), (-2, 1), (-2, -1),
            (1, 2), (1, -2), (-1, 2), (-1, -2),
        ] {
            let nr = r + dr;
            let nf = f + df;
            if (0..8).contains(&nr) && (0..8).contains(&nf) {
                knight[sq] |= 1u64 << ((nr * 8 + nf) as usize);
            }
        }

        for dr in -1..=1 {
            for df in -1..=1 {
                if dr == 0 && df == 0 {
                    continue;
                }
                let nr = r + dr;
                let nf = f + df;
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    king[sq] |= 1u64 << ((nr * 8 + nf) as usize);
                }
            }
        }

        if r < 7 {
            if f > 0 {
                pawn[0][sq] |= 1u64 << (((r + 1) * 8 + (f - 1)) as usize);
            }
            if f < 7 {
                pawn[0][sq] |= 1u64 << (((r + 1) * 8 + (f + 1)) as usize);
            }
        }
        if r > 0 {
            if f > 0 {
                pawn[1][sq] |= 1u64 << (((r - 1) * 8 + (f - 1)) as usize);
            }
            if f < 7 {
                pawn[1][sq] |= 1u64 << (((r - 1) * 8 + (f + 1)) as usize);
            }
        }
    }

    let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
    let mut rook_magics = [MagicEntry::default(); 64];
    let mut bishop_magics = [MagicEntry::default(); 64];
    let mut rook_table = Vec::with_capacity(102_400);
    let mut bishop_table = Vec::with_capacity(5_248);

    for sq in 0..64 {
        rook_magics[sq] = find_magic_for_sq(sq, true, &mut rng, &mut rook_table);
        bishop_magics[sq] = find_magic_for_sq(sq, false, &mut rng, &mut bishop_table);
    }

    AttackTables {
        knight,
        king,
        pawn,
        rook_magics,
        bishop_magics,
        rook_table,
        bishop_table,
    }
}

pub fn init() {
    let _ = TABLES.get_or_init(build_tables);
}

#[inline(always)]
fn tables() -> &'static AttackTables {
    TABLES.get_or_init(build_tables)
}

#[inline(always)]
pub fn knight_attacks(sq: usize) -> u64 {
    unsafe { *tables().knight.get_unchecked(sq) }
}

#[inline(always)]
pub fn king_attacks(sq: usize) -> u64 {
    unsafe { *tables().king.get_unchecked(sq) }
}

#[inline(always)]
pub fn pawn_attacks(color: usize, sq: usize) -> u64 {
    unsafe { *tables().pawn.get_unchecked(color).get_unchecked(sq) }
}

#[inline(always)]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = tables();
    unsafe {
        let entry = t.rook_magics.get_unchecked(sq);
        let idx = ((occ & entry.mask).wrapping_mul(entry.magic) >> entry.shift) as usize;
        *t.rook_table.get_unchecked(entry.offset + idx)
    }
}

#[inline(always)]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = tables();
    unsafe {
        let entry = t.bishop_magics.get_unchecked(sq);
        let idx = ((occ & entry.mask).wrapping_mul(entry.magic) >> entry.shift) as usize;
        *t.bishop_table.get_unchecked(entry.offset + idx)
    }
}

#[inline(always)]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    rook_attacks(sq, occ) | bishop_attacks(sq, occ)
}
