use crate::Line;

/// Rows that `short` prompts run before one of `rows`.
fn rows_first(slots: usize, rows: u64, short: u64) -> u64 {
    let mut clock = Line::default();
    let long = clock.turn(rows, slots);
    let mut line: Vec<u64> = (1..slots).map(|_| clock.turn(short, slots)).collect();
    let mut before = 0;
    while let Some(at) = (0..line.len()).min_by_key(|&at| line[at]) {
        if line[at] >= long {
            break;
        }
        // Its last row joins a check.
        clock.fed(short as usize - 1);
        before += short - 1;
        // Each that ends makes room for the next.
        line[at] = clock.turn(short, slots);
    }
    before
}

/// Later prompts pass until each slot ran as many rows.
#[test]
fn long_prompt_waits_bounded() {
    for (slots, rows, short) in [(3, 240, 8), (5, 200, 30), (16, 30_000, 40)] {
        let before = rows_first(slots, rows, short);
        let most = slots as u64 * rows;
        assert!(before > most / 2 && before <= most, "{before} of {most}");
    }
}
