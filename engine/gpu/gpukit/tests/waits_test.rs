//! Times the waits of a launch before it computes.

#![cfg(feature = "intel")]

use tessera_gpukit::Error;
use tessera_gpukit::device::Device;
use tessera_gpukit::intel::Context;
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_gpukit::testing;

/// Macros of kernels whose threads end right after their waits.
const HEAD: &str = r#"
#define PROBE(THREADS) \
    __attribute__((intel_reqd_sub_group_size(16))) \
    __attribute__((reqd_work_group_size(16 * (THREADS), 1, 1))) kernel void
#define P3 global const uint *at, global uint *out, global uint *a
#define P4 P3, global uint *b
#define SUM3 ((ulong)at ^ (ulong)out ^ (ulong)a)
#define SUM4 (SUM3 ^ (ulong)b)
// Never true, but known only once V is there.
#define NEEDS(V) \
    if ((ulong)(V) == (ulong)get_group_id(0)) { out[0] = 1u; }
"#;

const PROBES: &str = r#"
PROBE(1) p4(P4) { NEEDS(SUM4) }
PROBE(1) p3n2(P3, uint c, uint d) { NEEDS(SUM3 ^ c ^ d) }
PROBE(1) p5(P4, global uint *c) { NEEDS(SUM4 ^ (ulong)c) }
PROBE(1) p4n2(P4, uint c, uint d) { NEEDS(SUM4 ^ c ^ d) }
PROBE(1) p4n17(
    P4, uint c, uint d, uint e, uint f, uint g, uint h, uint i, uint j,
    uint k, uint l, uint m, uint n, uint o, uint p, uint q, uint r, uint s) {
    NEEDS(SUM4 ^ c ^ d ^ e ^ f ^ g ^ h ^ i ^ j
        ^ k ^ l ^ m ^ n ^ o ^ p ^ q ^ r ^ s)
}

PROBE(1) ids(P4) { NEEDS(SUM4 ^ get_local_id(0)) }

#define CHAIN(NAME, LINKS) \
    PROBE(1) NAME(P4) { \
        uint i = 0u; \
        __attribute__((opencl_unroll_hint)) \
        for (uint n = 0u; n < LINKS; n++) { i = at[i]; } \
        NEEDS(SUM4 ^ i) \
    }
CHAIN(one, 1u)
CHAIN(two, 2u)
CHAIN(four, 4u)

PROBE(4) meet(P4) {
    local uint said[64];
    uint me = get_sub_group_id() * 16u + get_sub_group_local_id();
    said[me] = get_group_id(0);
    barrier(CLK_LOCAL_MEM_FENCE);
    NEEDS(SUM4 ^ said[(me + 16u) & 63u])
}
"#;

/// Apart, as a table costs every kernel of its text.
const TABLE: &str = r#"
#define ROW(N) N * N + 7u, N * 31u, N ^ 85u, N * N * N + 3u
constant uint TABLE[64] = {
    ROW(1u), ROW(2u), ROW(3u), ROW(4u), ROW(5u), ROW(6u), ROW(7u), ROW(8u),
    ROW(9u), ROW(10u), ROW(11u), ROW(12u), ROW(13u), ROW(14u), ROW(15u),
    ROW(16u)};
PROBE(1) table(P4) { NEEDS(SUM4 ^ TABLE[(uint)get_group_id(0) & 63u]) }
"#;

/// An entry with its arguments and threads a group.
struct Case {
    name: &'static str,
    waits: &'static str,
    pointers: usize,
    numbers: usize,
    threads: u32,
}

const fn case(name: &'static str, waits: &'static str, pointers: usize, numbers: usize) -> Case {
    Case {
        name,
        waits,
        pointers,
        numbers,
        threads: 1,
    }
}

const PLAIN: [Case; 8] = [
    case("p4", "nothing, 32 bytes in 4 pointers", 4, 0),
    case("p3n2", "nothing, 32 bytes with 2 numbers", 3, 2),
    case("p5", "40 bytes, 5 pointers", 5, 0),
    case("p4n2", "40 bytes, 4 pointers and 2 numbers", 4, 2),
    case("p4n17", "100 bytes, 4 pointers and 17 numbers", 4, 17),
    case("table", "a constant table, 32 bytes", 4, 0),
    case("ids", "get_local_id, 32 bytes", 4, 0),
    Case {
        threads: 4,
        ..case("meet", "a barrier of 4 threads", 4, 0)
    },
];

const CHAINS: [Case; 3] = [
    case("one", "1 load", 4, 0),
    case("two", "2 loads, one after the other", 4, 0),
    case("four", "4 loads, one after the other", 4, 0),
];

/// Bytes between two links of a chain, and between chains.
const LAYOUTS: [(&str, u64, u64); 3] = [
    ("the cache", 4096, 0),
    ("memory, one page a launch", 4096, REGION),
    ("memory, a page a load", 2_621_440, REGION),
];
const LINKS: u64 = 4;
const REGION: u64 = 5 * 2_621_440;
const LAUNCHES: u64 = 48;
/// Bytes that empty the caches and keep the clocks up.
const FLUSH: usize = 256 << 20;
const RUNS: usize = 9;

struct Card {
    ctx: Context,
    at: u64,
    out: u64,
    flush: u64,
}

impl Card {
    fn open() -> Result<Self, Error> {
        let ctx = Context::open()?;
        let at = ctx.alloc((LAUNCHES * REGION) as usize)?;
        let out = ctx.alloc(4096)?;
        let flush = ctx.alloc(FLUSH)?;
        Ok(Self {
            ctx,
            at,
            out,
            flush,
        })
    }

    /// Writes one chain into every region.
    fn chains(&self, hop: u64) -> Result<(), Error> {
        for link in 0..LAUNCHES * LINKS {
            let (region, n) = (link / LINKS, link % LINKS);
            let next = ((n + 1) * hop / 4) as u32;
            let place = self.at + region * REGION + n * hop;
            self.ctx.upload(place, &next.to_le_bytes())?;
        }
        Ok(())
    }

    /// Microseconds a launch, by itself and in a recorded list.
    fn times(
        &self,
        (case, kernel): (&Case, &<Context as Device>::Kernel),
        groups: u32,
        region: u64,
    ) -> Result<[f64; 2], Error> {
        let launch = |n: u64| {
            let mut args = KernelArgs::new();
            args.device_ptr(self.at + n * region);
            for _ in 1..case.pointers {
                args.device_ptr(self.out);
            }
            for _ in 0..case.numbers {
                args.u32(0);
            }
            let block = (16 * case.threads, 1, 1);
            self.ctx.launch(kernel, (groups, 1, 1), block, 0, &mut args)
        };
        let list = self.ctx.capture(|| (0..LAUNCHES).try_for_each(launch))?;
        let busy = || (0..20).try_for_each(|_| self.ctx.zero(self.flush, FLUSH));
        let mut runs = [Vec::new(), Vec::new()];
        for _ in 0..RUNS {
            busy()?;
            for n in 0..LAUNCHES {
                self.ctx.stamp()?;
                launch(n)?;
            }
            self.ctx.stamp()?;
            runs[0].push(self.ctx.stamps()?.iter().sum::<f64>());
            busy()?;
            self.ctx.stamp()?;
            self.ctx.replay(&list)?;
            self.ctx.stamp()?;
            runs[1].push(self.ctx.stamps()?.iter().sum::<f64>());
        }
        Ok(runs.map(|mut all| {
            all.sort_unstable_by(f64::total_cmp);
            all[RUNS / 2] * 1e6 / LAUNCHES as f64
        }))
    }

    fn line(&self, case: &Case, region: u64) {
        let body = if case.name == "table" { TABLE } else { PROBES };
        let kernel = self.ctx.compile(&format!("{HEAD}{body}"), case.name);
        let kernel = kernel.expect(case.name);
        let [few, many] = [1, 288].map(|groups| {
            let times = self.times((case, &kernel), groups, region);
            times.expect(case.name)
        });
        println!(
            "{:40} {:6.2} / {:6.2} {:12.2} / {:6.2}",
            case.waits, few[0], few[1], many[0], many[1]
        );
    }
}

#[test]
fn waits_on_card() {
    if !testing::intel_requested() {
        return println!("skipped without a card");
    }
    let card = Card::open().expect("a card");
    println!("us a launch, by itself / in a recorded list");
    println!("{:40} {:>15} {:>21}", "waits for", "1 group", "288 groups");
    PLAIN.iter().for_each(|case| card.line(case, 0));
    for (from, hop, region) in LAYOUTS {
        card.chains(hop).expect("chains");
        println!("loads from {from}");
        CHAINS.iter().for_each(|case| card.line(case, region));
    }
}
