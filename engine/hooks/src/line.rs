//! A clock that waiting prompts share.

/// When each prompt would end if all shared launches.
#[derive(Default)]
pub struct Line {
    /// Most prompts that share the clock.
    most: u64,
    /// Rows each prompt had by now.
    clock: u64,
    /// Rows run that the clock has yet to share.
    spare: u64,
    /// When the clock ends each prompt in line.
    turns: Vec<u64>,
}

impl Line {
    /// When a new prompt with `rows` left would end.
    pub fn turn(&mut self, rows: u64, slots: usize) -> u64 {
        let turn = self.clock + rows;
        // No more share, which bounds how long it waits.
        self.most = slots as u64;
        self.turns.push(turn);
        turn
    }

    /// Takes out a prompt that leaves the line early.
    pub fn leave(&mut self, turn: Option<u64>) {
        if let Some(at) = self.turns.iter().position(|&t| Some(t) == turn) {
            self.turns.swap_remove(at);
        }
    }

    /// Shares the `rows` of a piece among all in line.
    pub fn fed(&mut self, rows: usize) {
        self.spare += rows as u64;
        while let Some(&next) = self.turns.iter().min() {
            let line = self.most.min(self.turns.len() as u64);
            let step = (self.spare / line).min(next - self.clock);
            self.clock += step;
            self.spare -= step * line;
            if self.clock < next {
                return;
            }
            self.turns.retain(|&turn| turn > next);
        }
        self.spare = 0;
    }

    /// All that later turns depend on.
    pub fn state(&self) -> [u64; 3] {
        [self.clock, self.spare, self.turns.len() as u64]
    }
}
