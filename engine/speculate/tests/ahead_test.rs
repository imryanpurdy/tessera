//! Prompt pieces that still run while the next is prepared.

mod common;

use common::{asks, collect_ids, host_settings, loopback_links, open_mtp_pair, sink, tight_paged};
use std::sync::{Arc, Mutex};
use tessera_engine::comm::{Error, Sockets, Transport};
use tessera_engine::{Batch, Fair, Request, Sink};
use tessera_lower::Knobs;
use tessera_models::mistral5::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_speculate::BatchMtp;

/// Rows of a prompt piece, the fewest that run ahead.
const CHUNK: usize = 256;
/// Whole pieces beside no other row, and no measured times.
const KNOBS: &str =
    "spec:prefill_slices=1,spec:draft_mode=2,spec:batch_depth=2,batch:alone=1,batch:ahead";

/// A rank's messages over one link, in order.
type Sent = Arc<Mutex<Vec<Vec<u8>>>>;

/// A link that keeps what its rank sends.
struct Kept(Sockets, Sent);

impl Transport for Kept {
    fn rank(&self) -> u32 {
        self.0.rank()
    }
    fn ranks(&self) -> u32 {
        self.0.ranks()
    }
    fn exchange(&mut self, mine: &[u8]) -> Result<Vec<Vec<u8>>, Error> {
        self.1.lock().unwrap().push(mine.to_vec());
        self.0.exchange(mine)
    }
}

/// Either server, a step at a time.
trait Server {
    fn put(&mut self, request: Request, sink: Sink);
    fn turn(&mut self) -> bool;
}

impl Server for Batch<'_> {
    fn put(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn turn(&mut self) -> bool {
        self.step().unwrap()
    }
}

impl Server for BatchMtp<'_> {
    fn put(&mut self, request: Request, sink: Sink) {
        self.submit(request, sink);
    }
    fn turn(&mut self) -> bool {
        self.step().unwrap()
    }
}

/// Answers to a long prompt, and to two sent together.
fn answers(server: &mut dyn Server) -> Vec<Vec<u32>> {
    let ramp = |len: usize, mul: u32| -> Vec<u32> {
        (0..len as u32).map(|i| (i * mul + 2) % 60).collect()
    };
    let long = 2 * CHUNK + 40;
    let prompts = [
        (ramp(long, 5), 6),
        (ramp(20, 3), 24),
        (ramp(long - 9, 7), 6),
    ];
    let mut events = Vec::new();
    for (at, ask) in asks(&prompts).into_iter().enumerate() {
        let (to, from) = sink();
        server.put(ask, to);
        events.push(from);
        while at == 0 && server.turn() {}
    }
    while server.turn() {}
    let ids =
        |from: &std::sync::mpsc::Receiver<_>| collect_ids(&from.try_iter().collect::<Vec<_>>());
    events.iter().map(ids).collect()
}

/// A rank's server. Rank 0 leads and gives its answers.
fn rank(drafts: bool, parts: u32, [sums, ctrl]: [Kept; 2]) -> (Vec<Vec<u32>>, u64) {
    let (page, lead) = (tight_paged(1, 1).1, sums.rank() == 0);
    let ctx = (3 * CHUNK).next_multiple_of(page);
    let mut cfg = Config::mistral5_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (3, ctx as u64);
    cfg.stack.taps = vec![mtp_tap_layer(&cfg)];
    let graphs = (
        stepper::<Moe>(&cfg),
        mtp_stepper::<Moe>(&mtp_config(&cfg)),
        ctx,
    );
    let (paged, settings) = (tight_paged(12 * ctx / page, 1).0, host_settings());
    let links: (Box<dyn Transport>, Box<dyn Transport>) = (Box::new(sums), Box::new(ctrl));
    let (mut target, mut drafter) =
        open_mtp_pair(graphs, (&paged, &settings), (301, 307), None, links);
    let mut set = Knobs::default();
    let knobs = format!("{KNOBS}={parts}");
    knobs.split(',').for_each(|k| set.parse(k).unwrap());
    target.set_knobs(&set);
    let mut ids = Vec::new();
    if drafts {
        let mut batch = BatchMtp::new(&mut target, &mut drafter, 2)
            .unwrap()
            .with_knobs(|kernel, name| set.get(kernel, name))
            .with_prefill_chunk(CHUNK);
        match lead {
            true => ids = answers(&mut batch),
            false => batch.follow().unwrap(),
        }
    } else if lead {
        let mut batch = Batch::new(&mut target, Box::new(Fair));
        batch.budget(CHUNK);
        ids = answers(&mut batch);
    } else {
        target.follow().unwrap();
    }
    if lead {
        target.dismiss().unwrap();
    }
    let marks = drafter.runner_mut().ahead().unwrap().mark().unwrap();
    (ids, marks - 1)
}

/// Answers, all that both ranks sent, and drafter launches behind.
type Served = (Vec<Vec<u32>>, [Vec<Vec<u8>>; 4], [u64; 2]);

fn serve(drafts: bool, parts: u32) -> Served {
    let [[s0, s1], [c0, c1]] = loopback_links();
    let sent: [Sent; 4] = Default::default();
    let mut logs = sent.iter().cloned();
    let [s0, c0, s1, c1] = [s0, c0, s1, c1].map(|link| Kept(link, logs.next().unwrap()));
    let follower = std::thread::spawn(move || rank(drafts, parts, [s1, c1]).1);
    let (ids, marks) = rank(drafts, parts, [s0, c0]);
    let marks = [marks, follower.join().unwrap()];
    (
        ids,
        sent.map(|s| std::mem::take(&mut *s.lock().unwrap())),
        marks,
    )
}

/// Pieces that run ahead keep every token and vote.
fn check(drafts: bool) {
    let (want, sent, none) = serve(drafts, 0);
    assert_eq!(want.iter().map(Vec::len).collect::<Vec<_>>(), [6, 24, 6]);
    let (got, same, behind) = serve(drafts, 8);
    assert_eq!((got, none), (want, [0, 0]));
    for (at, (same, sent)) in same.iter().zip(&sent).enumerate() {
        let differ = same.iter().zip(sent).position(|(a, b)| a != b);
        assert_eq!((same.len(), differ), (sent.len(), None), "link {at}");
    }
    // Two of three pieces of each long prompt.
    assert_eq!(behind, if drafts { [4, 4] } else { [0, 0] });
}

#[test]
fn plain_ranks_run_ahead() {
    check(false);
}

#[test]
fn drafting_ranks_run_ahead() {
    check(true);
}
