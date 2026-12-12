use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::board::{Board, STARTPOS_FEN};
use crate::eval::NnueNetwork;
use crate::movegen::perft;
use crate::search::{start_search, SearchLimits};
use crate::tt::TranspositionTable;

pub fn uci_loop() {
    let stdin = io::stdin();
    let mut board = Board::startpos();
    let mut rep_history: Vec<u64> = Vec::with_capacity(256);
    let mut tt = Arc::new(TranspositionTable::new(64));
    let mut nnue: Option<Arc<NnueNetwork>> = None;
    let mut threads: usize = 1;

    let stop_flag = Arc::new(AtomicBool::new(false));
    let mut search_handle: Option<JoinHandle<()>> = None;

    let stop_and_join = |flag: &Arc<AtomicBool>, handle: &mut Option<JoinHandle<()>>| {
        flag.store(true, Ordering::SeqCst);
        if let Some(h) = handle.take() {
            let _ = h.join();
        }
    };

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();

        match tokens[0] {
            "uci" => {
                println!("id name Obsidian-RS 1.0");
                println!("id author Rust Chess Architecture");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name EvalFile type string default <empty>");
                println!("uciok");
                let _ = io::stdout().flush();
            }
            "isready" => {
                println!("readyok");
                let _ = io::stdout().flush();
            }
            "setoption" => {
                stop_and_join(&stop_flag, &mut search_handle);
                if let Some(name_pos) = tokens.iter().position(|&t| t == "name") {
                    if let Some(val_pos) = tokens.iter().position(|&t| t == "value") {
                        let name = tokens[name_pos + 1..val_pos].join(" ");
                        let value = tokens[val_pos + 1..].join(" ");
                        match name.to_lowercase().as_str() {
                            "hash" => {
                                if let Ok(mb) = value.parse::<usize>() {
                                    tt = Arc::new(TranspositionTable::new(mb.clamp(1, 4096)));
                                }
                            }
                            "threads" => {
                                if let Ok(t) = value.parse::<usize>() {
                                    threads = t.clamp(1, 64);
                                }
                            }
                            "evalfile" => {
                                if value.is_empty() || value == "<empty>" {
                                    nnue = None;
                                } else {
                                    match NnueNetwork::from_file(&value) {
                                        Ok(net) => {
                                            nnue = Some(Arc::new(net));
                                            println!("info string Loaded NNUE weights from {value}");
                                        }
                                        Err(e) => {
                                            println!("info string Failed to load NNUE: {e}");
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            "ucinewgame" => {
                stop_and_join(&stop_flag, &mut search_handle);
                tt.clear();
                board = Board::startpos();
                rep_history.clear();
            }
            "position" => {
                stop_and_join(&stop_flag, &mut search_handle);
                let mut idx = 1usize;
                rep_history.clear();

                if idx < tokens.len() && tokens[idx] == "startpos" {
                    board = Board::startpos();
                    idx += 1;
                } else if idx < tokens.len() && tokens[idx] == "fen" {
                    idx += 1;
                    let mut fen_parts = Vec::new();
                    while idx < tokens.len() && tokens[idx] != "moves" {
                        fen_parts.push(tokens[idx]);
                        idx += 1;
                    }
                    let fen = if fen_parts.is_empty() {
                        STARTPOS_FEN.to_string()
                    } else {
                        fen_parts.join(" ")
                    };
                    if let Ok(b) = Board::from_fen(&fen) {
                        board = b;
                    }
                }

                if idx < tokens.len() && tokens[idx] == "moves" {
                    idx += 1;
                    while idx < tokens.len() {
                        if let Some(mv) = board.parse_uci_move(tokens[idx]) {
                            rep_history.push(board.hash);
                            if let Some(next) = board.make_move(mv) {
                                board = next;
                            }
                        }
                        idx += 1;
                    }
                }
            }
            "go" => {
                stop_and_join(&stop_flag, &mut search_handle);
                let mut limits = SearchLimits::default();
                let mut i = 1usize;
                while i < tokens.len() {
                    match tokens[i] {
                        "wtime" if i + 1 < tokens.len() => {
                            limits.wtime = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "btime" if i + 1 < tokens.len() => {
                            limits.btime = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "winc" if i + 1 < tokens.len() => {
                            limits.winc = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "binc" if i + 1 < tokens.len() => {
                            limits.binc = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "movetime" if i + 1 < tokens.len() => {
                            limits.movetime = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "depth" if i + 1 < tokens.len() => {
                            limits.depth = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "nodes" if i + 1 < tokens.len() => {
                            limits.nodes = tokens[i + 1].parse().ok();
                            i += 1;
                        }
                        "infinite" => {
                            limits.infinite = true;
                        }
                        _ => {}
                    }
                    i += 1;
                }

                stop_flag.store(false, Ordering::SeqCst);
                let b_copy = board;
                let hist_copy = rep_history.clone();
                let tt_c = Arc::clone(&tt);
                let nnue_c = nnue.clone();
                let flag_c = Arc::clone(&stop_flag);
                let t_count = threads;

                let builder = thread::Builder::new()
                    .name("search-coordinator".into())
                    .stack_size(8 * 1024 * 1024);

                search_handle = builder
                    .spawn(move || {
                        let best = start_search(
                            b_copy,
                            hist_copy,
                            tt_c,
                            nnue_c,
                            limits,
                            t_count,
                            flag_c,
                        );
                        println!("bestmove {}", best.to_uci());
                        let _ = io::stdout().flush();
                    })
                    .ok();
            }
            "stop" => {
                stop_and_join(&stop_flag, &mut search_handle);
            }
            "quit" => {
                stop_and_join(&stop_flag, &mut search_handle);
                break;
            }
            "d" => {
                board.print_board();
            }
            "perft" => {
                stop_and_join(&stop_flag, &mut search_handle);
                let depth = tokens.get(1).and_then(|s| s.parse::<u8>().ok()).unwrap_or(5);
                let t0 = Instant::now();
                let nodes = perft(&board, depth);
                let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "Perft({depth}) = {nodes} nodes in {:.3}s ({:.2} MNPS)",
                    elapsed,
                    (nodes as f64 / elapsed) / 1_000_000.0
                );
            }
            _ => {}
        }
    }
}
