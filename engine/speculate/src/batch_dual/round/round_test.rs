use super::*;
struct Spy<'a> {
    inner: &'a mut tessera_engine::Engine,
    n: [usize; 2],
}
impl Hooks for Spy<'_> {
    tessera_speculate_cases::fwd_hooks_common!();
    tessera_speculate_cases::fwd_hooks_common! { @m fn lanes(&self) -> Option<&tessera_engine_hooks::Lanes>; fn logits_local(&mut self, r: &[Row], p: &[u32], t: bool, k: bool) -> Res<(Vec<f32>, usize, Option<TapsBuf>)>; fn launch_local(&mut self, r: &[Row], p: &[u32], h: tessera_engine_hooks::Head, t: bool, k: bool) -> Res<(Vec<u32>, Option<TapsBuf>)>; }
    fn hint_ple_discard(&mut self, r: Vec<Row>) {
        (self.n[0] += r.len(), Hooks::hint_ple_discard(self.inner, r)).1
    }
    fn warm_ple(&mut self, r: Vec<Row>) {
        (self.n[1] += r.len(), self.inner.warm_ple(r)).1
    }
}
#[test]
fn interleaved_ple_hint() {
    let (tg, dg) = tessera_speculate_cases::testing::tp_kv_grow::mtp_pair();
    let (r, s) = (Default::default(), tessera_engine::testing::host_settings());
    let mut te = tessera_engine::Engine::open(tg, 64, &r, &s).unwrap();
    let mut dr = tessera_speculate_draft::MtpDrafter::open(dg, 64, &r, &s).unwrap();
    te.set_ple(tessera_engine::PleStore::open(tessera_engine::testing::ple_table().1).unwrap());
    let (inner, n) = (&mut te, [0; 2]);
    let mut spy = Spy { inner, n };
    let mut b = crate::batch_spec::BatchMtp::new(&mut spy, &mut dr, 2).unwrap();
    b.core.prefill_chunk = 4;
    b.submit(tessera_engine::testing::req(&[1], 8), Box::new(|_| true));
    b.submit(tessera_engine::testing::req(&[1; 9], 4), Box::new(|_| true));
    assert!(b.step().unwrap() && !b.active.is_empty());
    b.hint_next_prefill(&[], 4, &|_, _, _, _| 0, &|_, _, _| false);
    b.warm_ple(None);
    b.prefilling[0].request.prompt_logprobs = Some(1);
    b.hint_next_prefill(&[], 4, &|_, _, _, _| 0, &|_, _, _| false);
    assert_eq!((drop(b), spy.n).1, [4, 3]);
}
#[test] #[rustfmt::skip]
fn line_rows_order() {
    let packed = |l: &[(u32, usize)], o, a: &[u64], r| { let mut q: std::collections::VecDeque<_> = l.iter().map(|&(s, n)| (s, vec![s; n])).collect(); let info = |s: &(u32, Vec<u32>)| (s.0, 0, s.1.len(), true); let (_, p) = crate::batch_dual::pack_prefill(&mut q, (usize::MAX, o, a, r), |_| 0, info, |s| &s.1); p.into_iter().map(|p| p.seq.0).collect::<Vec<_>>() };
    let l0 = [(2, 100), (0, 200), (1, 4)]; let l1 = [(0, 2048), (1, 100)]; let l2 = [(0, 2048), (1, 4), (2, 100), (3, 1000)]; let l3 = [(0, 1024), (1, 1023)]; let l4 = [(0, 1024), (1, 100), (2, 200)]; let l5 = [(0, 1024), (1, 2048)]; let a0 = [0; 3]; let a1 = [0; 2]; let a2 = [2, 1, 0, 3]; let a3 = [0, 1]; let a4 = [0, 2, 1]; let a5 = [1, 0];
    for (l, o, a, r, w) in [(&l0[..], 0, &a0[..], 0, vec![1, 2, 0]), (&l0[..], 0, &a0[..], 8, vec![1, 0, 2]), (&l1[..], 2, &a1[..], 32, vec![1, 0]), (&l2[..], 0, &a2[..], 0, vec![1, 2, 3, 0]), (&l2[..], 1, &a2[..], 0, vec![2, 1, 0, 3]), (&l2[..], 2, &a2[..], 0, vec![1, 2, 3, 0]), (&l3[..], 2, &a3[..], 0, vec![1, 0]), (&l5[..], 2, &a5[..], 0, vec![1, 0]), (&l4[..], 2, &a4[..], 0, vec![1, 2, 0]), (&l4[..], 2, &a4[..], 32, vec![2, 1, 0])] { assert_eq!(packed(l, o, a, r), w); }
}
