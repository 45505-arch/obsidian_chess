mod board;
mod eval;
mod magic;
mod movegen;
mod search;
mod tt;
mod uci;

fn main() {
    magic::init();
    board::init_zobrist();
    search::init_lmr();
    uci::uci_loop();
}
