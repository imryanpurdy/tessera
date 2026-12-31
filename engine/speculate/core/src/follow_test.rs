use crate::adaptive::ModeTokens;
use crate::admit::mode::Lone;
use crate::follow::{BATCH_GROW_TAG, bad_markers, decode_grow, decode_told, encode_grow};
use crate::pool::{
    Admitted, MAX_LINE_ROWS, Policy, SHORT_PREFILL_ROWS, WireMsg, decode_msg, encode_round,
    prefill_key,
};
use crate::spec_len::SpecLen;
use crate::suffix::SuffixCfg;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, ExactAdopt, Request, ThinkLimit, TokenSeq};

fn decode_grow_msg(bytes: &[u8]) -> Option<(usize, usize, bool)> {
    let mut r = Reader(bytes);
    (r.u32()? == BATCH_GROW_TAG)
        .then(|| decode_grow(&mut r))
        .flatten()
}

#[test]
fn grow_and_request_codec() {
    let grow = encode_grow(4, 150, true);
    assert_eq!(
        decode_told(&grow, decode_grow_msg).unwrap(),
        Some((4, 150, true))
    );
    let opt = encode_grow(2, 200, false);
    assert_eq!(
        decode_told(&opt, decode_grow_msg).unwrap(),
        Some((2, 200, false))
    );
    let mut bad_req = grow.clone();
    bad_req[12] = 2;
    assert!(matches!(
        decode_told(&bad_req, decode_grow_msg),
        Err(Error::Wire)
    ));
    assert!(matches!(
        decode_told(&grow[..grow.len() - 1], decode_grow_msg),
        Err(Error::Wire)
    ));
    let mut extra = grow;
    extra.push(0);
    assert!(matches!(
        decode_told(&extra, decode_grow_msg),
        Err(Error::Wire)
    ));
    let bad_tag = 99u32.to_le_bytes();
    assert!(matches!(
        decode_told(&bad_tag, decode_grow_msg),
        Err(Error::Wire)
    ));
    assert!(decode_told(&[], decode_grow_msg).unwrap().is_none());
    let big = (1usize << 32) + 1;
    let req = Request {
        tokens: vec![1, 2],
        max_tokens: big,
        min_tokens: big + 2,
        logprobs: Some(big + 6),
        ..Default::default()
    };
    let mut rw = Writer(Vec::new());
    req.encode(&mut rw);
    let rdec = Request::decode(&mut Reader(&rw.0)).unwrap();
    assert_eq!(rdec.max_tokens, u32::MAX as usize);
    assert_eq!(rdec.min_tokens, u32::MAX as usize);
    assert_eq!(rdec.logprobs, Some(u32::MAX as usize));
    let bad_tok = TokenSeq {
        ids: [1, 2, 3, 4],
        len: 5,
    };
    let bad_req = Request {
        tokens: vec![1, 2],
        think: Some(ThinkLimit {
            open: bad_tok,
            close: TokenSeq::one(2),
            budget: 8,
            inside: false,
        }),
        ..Default::default()
    };
    assert!(bad_markers(&bad_req));
    let sent = Policy {
        chunk: 64,
        prefill_rows: 0,
        pool: [150, 200],
        lone: Lone { least: 3, near: 3 },
        probe: 7,
        suffix: SuffixCfg {
            min_len: 5,
            max_k: 12,
            bypass_min: 7,
            ..SuffixCfg::default()
        },
        gumbel: false,
        residual: false,
        draft_temp_cap_milli: 0,
        draft_off: false,
        pack: true,
        prefill_order: 0,
        headroom: 512,
        chain_cfg: [1, 50, 0],
        chain_max_batch: 0,
        line_rows: 0,
        wide_conf: 50,
    };
    let rt = |p: Policy| {
        let mut w = Writer(Vec::new());
        p.encode(&mut w);
        assert_eq!(Policy::decode(&mut Reader(&w.0)), Some(p));
        w.0.len()
    };
    let base_len = rt(sent);
    rt(Policy {
        chain_max_batch: 1,
        ..sent
    });
    let capped = Policy {
        gumbel: true,
        residual: true,
        draft_temp_cap_milli: 500,
        ..sent
    };
    assert_eq!(rt(capped), base_len + 8);
    let off = Policy {
        draft_off: true,
        ..capped
    };
    rt(off);
    rt(Policy {
        prefill_rows: 32,
        pack: false,
        prefill_order: 2,
        line_rows: 17,
        ..off
    });
    let (mut max, mut clamped, mut invalid) = (off, Writer(Vec::new()), Writer(Vec::new()));
    max.line_rows = MAX_LINE_ROWS;
    rt(max);
    let mut over = max;
    over.line_rows = MAX_LINE_ROWS + 99;
    over.encode(&mut clamped);
    assert_eq!(Policy::decode(&mut Reader(&clamped.0)), Some(max));
    sent.encode(&mut invalid);
    let at = invalid.0.len() - 8;
    invalid.0[at..].copy_from_slice(&((MAX_LINE_ROWS + 1) as u64).to_le_bytes());
    assert_eq!(Policy::decode(&mut Reader(&invalid.0)), None);
}

#[test]
fn round_wire_codec() {
    let grow = encode_grow(4, 150, true);
    assert!(matches!(
        decode_told(&grow, decode_msg).unwrap(),
        Some(WireMsg::Grow {
            need: 4,
            pct: 150,
            required: true
        })
    ));
    let mut mtoks = ModeTokens::default();
    mtoks.backticks.insert(9, "```".to_owned());
    (mtoks.tool_open, mtoks.tool_close) = (vec![3, 4], vec![5]);
    let policy = Policy {
        chunk: 64,
        prefill_rows: 0,
        pool: [150, 4],
        lone: Lone::default(),
        probe: 16,
        suffix: SuffixCfg::OFF,
        gumbel: false,
        residual: false,
        draft_temp_cap_milli: 0,
        draft_off: false,
        pack: true,
        prefill_order: 0,
        headroom: 64,
        chain_cfg: [1, 50, 0],
        chain_max_batch: 0,
        line_rows: 0,
        wide_conf: 25,
    };
    let (spec, toks) = (SpecLen::fixed(2), ModeTokens::default());
    for frame in [
        encode_round(7, &[1], &[], None, policy, &[], None),
        encode_round(7, &[], &[], None, policy, &[1, 2], Some((&spec, &toks))),
    ] {
        for cut in 1..frame.len() {
            assert!(matches!(
                decode_told(&frame[..cut], decode_msg),
                Err(Error::Wire)
            ));
        }
    }
    let mut oom = Writer(Vec::new());
    oom.u32(2).u32(7).u32s(&[]).u32(u32::MAX);
    assert!(matches!(decode_told(&oom.0, decode_msg), Err(Error::Wire)));
    let mk_adm = |skip, request| Admitted {
        slot: 0,
        adopt: ExactAdopt::plain(0, skip),
        request,
        sink: None,
        guided: false,
        mrope_delta: 0,
    };
    for adm in [
        mk_adm(0, Request::default()),
        mk_adm(
            2,
            Request {
                tokens: vec![1, 2],
                ..Default::default()
            },
        ),
    ] {
        let frame = encode_round(7, &[], &[adm], None, policy, &[], None);
        assert!(matches!(decode_told(&frame, decode_msg), Err(Error::Wire)));
    }
    let zero_chunk = Policy { chunk: 0, ..policy };
    let zframe = encode_round(7, &[], &[], None, zero_chunk, &[], None);
    assert!(matches!(decode_told(&zframe, decode_msg), Err(Error::Wire)));
    let tuned = SpecLen::fixed(3).tuned(&|_, n| (n == "lp_scale").then_some(1450));
    let adm = Admitted {
        slot: 2,
        adopt: ExactAdopt::plain(2, 5),
        request: Request {
            tokens: vec![1; 6],
            ..Default::default()
        },
        sink: None,
        guided: true,
        mrope_delta: -2,
    };
    let synced = encode_round(9, &[], &[adm], None, policy, &[], Some((&tuned, &mtoks)));
    let WireMsg::Step(d) = decode_told(&synced, decode_msg).unwrap().unwrap() else {
        panic!("expected step message");
    };
    assert_eq!(
        (d.0, d.2[0].guided, d.2[0].mrope_delta, d.6),
        (9, true, -2, Some((tuned, mtoks)))
    );
    assert!(decode_told(&[], decode_msg).unwrap().is_none());
}

#[test]
fn prefill_key_order() {
    let s = SHORT_PREFILL_ROWS;
    assert!(prefill_key(2, 2048, 7, 0, 32).0);
    for (order, rem, line_rows, want) in [
        (0, 100, 0, (false, 100, 0, 1)),
        (0, 100, 32, (false, 32, 0, 1)),
        (1, 100, 32, (false, 0, 7, 1)),
        (2, s - 1, 0, (false, s - 1, 7, 1)),
        (2, s, 0, (true, 0, 7, 1)),
        (2, s + 1, 0, (true, 0, 7, 1)),
        (2, 100, 32, (false, 32, 7, 1)),
        (2, 100, 128, (false, 100, 7, 1)),
    ] {
        assert_eq!(prefill_key(order, rem, 7, 1, line_rows), want);
    }
}
