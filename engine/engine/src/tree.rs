//! Tree-mask speculative verification and snapshot KV compaction.

use crate::reads::Own;
use crate::{Engine, Error, Row, launch_of, row_bucket};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;
use tessera_engine_hooks::entries::conf_k;
use tessera_engine_hooks::{Pick, TapsBuf, VerifyOut, unembed_meta, visual};
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{EntryKind, Graph, Role};
use tessera_graph_passes::entry_weights;
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, PEEK, Plan, Slot, Wants};
use tessera_speculate::{MAX_TREE_NODES, parents_from_meta};

/// The entries that draft from the target's hidden rows.
pub(crate) struct Unembed {
    /// The entry that reads the target's own head.
    full: Option<usize>,
    /// The widest prefix of that head it can read.
    pub(crate) cap: Option<usize>,
    /// The entry with a shorter head, and its token ids.
    pub(crate) short: Option<(usize, Arc<[u32]>)>,
}

impl Unembed {
    pub(crate) fn of(graph: &Graph) -> Self {
        let (full, cap) = unembed_meta(graph);
        let short = None;
        Self { full, cap, short }
    }

    /// Sizes that plan `rows` hidden rows.
    fn sizes(&self, rows: usize, vocab: Option<usize>) -> Vec<(DimName, u64)> {
        let mut sizes = vec![(Rows, rows as u64)];
        sizes.extend(vocab.map(|v| (DimName::named("DraftVocab"), v as u64)));
        sizes
    }

    /// Lets `base` load the weights that only drafts read.
    pub(crate) fn hold_weights(
        &self,
        base: &mut Plan,
        (graph, device): (&Graph, &Device),
        plans: &mut Cache,
    ) -> Result<(), Error> {
        for (at, entry) in graph.entries.iter().enumerate() {
            let drafts = entry.kind == EntryKind::Forward
                && entry.inputs.iter().all(|p| p.role == Role::Taps);
            let held = |w: &u32| base.weights.iter().any(|l| l.weight == *w);
            if drafts && !entry_weights(graph, at).iter().all(held) {
                let drafted = plans.lower(graph, at, &self.sizes(1, self.cap), device)?;
                base.hold_weights(&drafted);
            }
        }
        Ok(())
    }
}

/// Prepared unembed plan and slot bindings awaiting input upload.
pub(crate) struct UnembedPlan {
    pub(crate) replan: Result<(), Error>,
    pub(crate) width: usize,
    pub(crate) filled: usize,
    pub(crate) in_slot: Slot,
    pub(crate) out_slot: Slot,
    pub(crate) logits_slot: Option<Slot>,
    pub(crate) top_k: Option<usize>,
    /// The columns `out_slot` holds, where ranks pick apart.
    pub(crate) own: Option<Own>,
}

/// The arguments and results of one unembed pass.
pub(crate) struct HeadPass {
    pub(crate) entry: usize,
    pub(crate) sizes: Vec<(DimName, u64)>,
    pub(crate) roles: &'static [Role],
    pub(crate) top_k: Option<usize>,
    own: Option<Own>,
}

/// Repeats the last `width` words of `src` to `filled` rows.
fn pad_rows(src: &[u32], width: usize, filled: usize) -> Vec<u32> {
    let mut out = src.to_vec();
    let tail = &src[src.len().saturating_sub(width)..];
    while out.len() < filled * width {
        out.extend_from_slice(if tail.is_empty() { &[0] } else { tail });
    }
    out
}

/// Validates per-slot rooted tree masks, bases, and parent rows.
fn validate_tree_parents(rows: &[Row], tree_meta: &[u32]) -> Result<Vec<u32>, Error> {
    let mut masks = Vec::with_capacity(rows.len());
    let mut parents = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        let base = tree_meta[i * 3];
        if base.checked_add(i as u32) != Some(rows[i].position)
            || (0..i).any(|j| rows[j].slot == rows[i].slot && tree_meta[j * 3] != base)
        {
            return Err(Error::Rows);
        }
        let mask = (u64::from(tree_meta[i * 3 + 2]) << 32) | u64::from(tree_meta[i * 3 + 1]);
        let valid = if i >= 63 {
            u64::MAX
        } else {
            (1u64 << (i + 1)) - 1
        };
        if (mask & !valid) != 0 || (mask & (1u64 << i)) == 0 {
            return Err(Error::Rows);
        }
        let strict = mask & !(1u64 << i);
        let parent = if strict == 0 {
            u32::MAX
        } else {
            let p = 63 - strict.leading_zeros();
            if rows[p as usize].slot != rows[i].slot || strict != masks[p as usize] {
                return Err(Error::Rows);
            }
            p
        };
        masks.push(mask);
        parents.push(parent);
    }
    Ok(parents)
}

impl Engine {
    /// Lets drafts read the shorter head that holds `ids`.
    pub fn set_draft_ids(&mut self, ids: Arc<[u32]>) -> Result<(), Error> {
        let short = |&at: &usize| {
            self.graph.entries[at].kind == EntryKind::Forward
                && crate::width(&self.graph, at, Role::Logits) == Some(ids.len())
                && self.own_part(at).is_some()
        };
        let entry = (0..self.graph.entries.len()).find(short);
        // Prefixes of the full head are cut another way.
        let entry = entry.filter(|_| self.unembed.cap.is_none());
        let mut digest = DefaultHasher::new();
        ids.hash(&mut digest);
        let (low, high) = self.runner.agree_range(digest.finish())?;
        if low != high {
            return Err(tessera_run::Error::OutputsDisagree.into());
        }
        self.unembed.short = Some((entry.ok_or(Error::Taps)?, ids));
        Ok(())
    }

    /// The unembed pass that drafts `filled` rows from `vocab_limit` ids.
    pub(crate) fn head_pass(
        &self,
        filled: usize,
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<HeadPass, Error> {
        let full = self.unembed.full.ok_or(Error::Taps)?;
        let short = self.unembed.short.as_ref();
        let short = short.filter(|(_, ids)| vocab_limit == Some(ids.len()));
        let entry = short.map_or(full, |(entry, _)| *entry);
        let active_vocab = self
            .unembed
            .cap
            .map(|cap| vocab_limit.unwrap_or(cap).clamp(1, cap));
        let top_k = want_lp
            .then(|| conf_k(&self.graph, full))
            .flatten()
            .filter(|&k| active_vocab.is_none_or(|v| v >= k));
        let want_logits = want_lp
            && top_k.is_none()
            && self.graph.entries[entry]
                .outputs
                .iter()
                .any(|o| o.role == Role::Logits);
        let own = match active_vocab {
            None if !want_logits => self.own_part(entry),
            _ => None,
        };
        let ids = short.map(|(_, ids)| ids.clone());
        let own = own.map(|(first, width)| Own { first, width, ids });
        let roles: &[Role] = if own.is_some() {
            &[Role::OwnLogits]
        } else if top_k.is_some() {
            &[Role::Candidates, Role::Picks]
        } else if want_logits {
            &[Role::Tokens, Role::Logits]
        } else {
            &[Role::Tokens]
        };
        Ok(HeadPass {
            entry,
            sizes: self.unembed.sizes(filled, active_vocab),
            roles,
            top_k,
            own,
        })
    }

    /// Plans an unembed pass and agrees plan/replan across ranks.
    pub(crate) fn plan_unembed(
        &mut self,
        rows: usize,
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<UnembedPlan, Error> {
        self.require_synced()?;
        let prep_plan = (|| -> Result<_, Error> {
            let filled = row_bucket(rows);
            let HeadPass {
                entry,
                sizes,
                roles,
                top_k,
                own,
            } = self.head_pass(filled, vocab_limit, want_lp)?;
            let want_logits = roles.contains(&Role::Logits);
            let width = self.graph.entries[entry]
                .inputs
                .first()
                .and_then(|p| p.ty.shape.0.last())
                .and_then(|d| d.value(&self.graph.dims, &|_| None))
                .map(|n| n as usize)
                .or(self.taps)
                .ok_or(Error::Taps)?;
            if rows == 0 {
                return Err(Error::Rows);
            }
            let wants = Wants::roles(&self.graph, entry, roles);
            let (plan, bound) =
                self.plans
                    .wanting_shared(&self.graph, entry, wants, &sizes, &[], &self.device)?;
            let kept: Vec<Role> = self.graph.entries[entry]
                .outputs
                .iter()
                .map(|o| o.role)
                .filter(|r| roles.contains(r))
                .collect();
            let slot_of = |role: Role| {
                kept.iter()
                    .position(|&r| r == role)
                    .map(|i| plan.outputs[i].slot)
            };
            let in_slot = plan.inputs[0];
            let (out_slot, logits_slot) = if own.is_some() {
                (slot_of(Role::OwnLogits).ok_or(Error::Taps)?, None)
            } else if top_k.is_some() {
                (
                    slot_of(Role::Candidates).ok_or(Error::Taps)?,
                    Some(slot_of(Role::Picks).ok_or(Error::Taps)?),
                )
            } else {
                (
                    slot_of(Role::Tokens).ok_or(Error::Taps)?,
                    want_logits.then(|| slot_of(Role::Logits)).flatten(),
                )
            };
            let up = UnembedPlan {
                replan: Ok(()),
                width,
                filled,
                in_slot,
                out_slot,
                logits_slot,
                top_k,
                own,
            };
            Ok((plan, bound, up))
        })();
        let (plan, bound, mut up) = self.agree_prep(prep_plan)?;
        let cur = &self.runner.base().plan;
        let had_commit = !cur.commit().is_empty();
        if !cur.kept.is_empty() {
            self.kept_plan = Some(Arc::clone(cur));
        }
        self.invalidate_bias_upload();
        self.invalidate_allow_ones();
        up.replan = (|| -> Result<(), Error> {
            self.runner.replan_shared(plan)?;
            if had_commit && let Some(v) = &mut self.verified {
                v.stale = true;
            }
            self.runner.bind_all(&bound);
            Ok(())
        })();
        Ok(up)
    }

    /// Whether this engine supports tree-mask verification and KV compaction.
    pub fn has_tree_verify(&self) -> bool {
        self.tree.is_some() && self.compact.is_some()
    }

    /// Runs rank-local tree-mask verification. Multi-rank callers must run lockstep.
    pub fn step_tree_verify(
        &mut self,
        rows: &[Row],
        rope_pos: &[u32],
        tree_meta: &[u32],
        picks: &[Pick],
        taps: bool,
    ) -> Result<(VerifyOut, Option<TapsBuf>), Error> {
        let entry = self.tree;
        let synced = self.require_synced().is_ok();
        let all_top = picks.iter().all(|p| *p == Pick::Top);
        let all_host = picks.iter().all(|p| *p == Pick::Host);
        let any_top = picks.contains(&Pick::Top);
        let rows_ok = self.check_rows(rows).is_ok()
            && rope_pos.len() == rows.len()
            && tree_meta.len() == rows.len() * 3
            && picks.len() == rows.len();
        let mode = u64::from(all_top)
            | (u64::from(all_host) << 1)
            | (u64::from(any_top) << 2)
            | (u64::from(taps) << 3);
        let (mlo, mhi) = self.runner.agree_range(mode)?;
        let base_err = if !synced {
            4u64
        } else if entry.is_none() || !rows_ok || mlo != mhi {
            1
        } else {
            0
        };
        let (_, bhi) = self.runner.agree_range(base_err)?;
        if bhi != 0 {
            return Err(match base_err.max(bhi) {
                4 => Error::Wire,
                _ => Error::Rows,
            });
        }
        let entry = entry.ok_or(Error::Rows)?;
        let top_ok = Wants::top_of_logits(&self.graph, entry);
        let host_only =
            all_host || (!all_top && any_top && self.runner.agree_range(u64::from(top_ok))?.0 == 0);
        let has_role = |r: Role| {
            self.graph.entries[entry]
                .outputs
                .iter()
                .any(|o| o.role == r)
        };
        let need_tok = all_top || (!host_only && any_top);
        let need_log = !all_top;
        let tree_vocab = crate::width(&self.graph, entry, Role::Logits);
        let tree_taps = crate::width(&self.graph, entry, Role::Taps);
        let role_err = if need_tok && !has_role(Role::Tokens) {
            1u64
        } else if taps && (tree_taps.is_none() || tree_taps != self.taps) {
            2
        } else if need_log && (tree_vocab.is_none() || tree_vocab != self.vocab) {
            3
        } else {
            0
        };
        let (_, rhi) = self.runner.agree_range(role_err)?;
        if rhi != 0 {
            return Err(match role_err.max(rhi) {
                2 => Error::Taps,
                3 => Error::Scores,
                _ => Error::Rows,
            });
        }
        let mut sync_dim = |need: bool, v: Option<usize>, err: Error| -> Result<usize, Error> {
            if !need {
                return Ok(0);
            }
            let x = v.ok_or(err)? as u64;
            let (lo, hi) = self.runner.agree_range(x)?;
            (lo == hi).then_some(x as usize).ok_or(Error::Rows)
        };
        let vocab = sync_dim(need_log, tree_vocab, Error::Scores)?;
        let tap_width = sync_dim(taps, tree_taps, Error::Taps)?;
        let first: &[Role] = if all_top {
            &[Role::Tokens]
        } else if host_only || !any_top {
            &[Role::Logits]
        } else {
            &[Role::Tokens, Role::Logits]
        };
        let mut roles = first.to_vec();
        if taps {
            roles.push(Role::Taps);
        }
        let outputs = self.run_tree_entry(entry, rows, rope_pos, tree_meta, &roles)?;
        let (tok_slot, log_slot, tap_slot) = {
            let order = &self.graph.entries[entry].outputs;
            let find = |role: Role| {
                order
                    .iter()
                    .filter(|o| roles.contains(&o.role))
                    .position(|o| o.role == role)
                    .map(|p| outputs[p])
            };
            (find(Role::Tokens), find(Role::Logits), find(Role::Taps))
        };
        let out = (|| -> Result<(VerifyOut, Option<TapsBuf>), Error> {
            let taps_buf = taps
                .then(|| self.taps_buf_local(tap_slot.ok_or(Error::Taps)?, rows.len(), tap_width))
                .transpose()?;
            let verify_out = if all_top {
                let mut ids = self.runner.ids(tok_slot.ok_or(Error::Rows)?)?;
                if ids.len() < rows.len() {
                    return Err(Error::Rows);
                }
                ids.truncate(rows.len());
                VerifyOut::Ids(ids)
            } else if host_only {
                let logits =
                    self.read_floats(log_slot.ok_or(Error::Scores)?, rows.len() * vocab)?;
                VerifyOut::Logits(logits, vocab)
            } else {
                self.read_mixed((tok_slot, log_slot), rows.len(), picks, vocab)?
            };
            Ok((verify_out, taps_buf))
        })();
        let (verify_out, taps_buf) = self.agree_prep(out)?;
        self.report();
        Ok((verify_out, taps_buf))
    }

    /// Lowers and launches the tree-verify entry for `roles`.
    fn run_tree_entry(
        &mut self,
        entry: usize,
        rows: &[Row],
        rope_pos: &[u32],
        tree_meta: &[u32],
        roles: &[Role],
    ) -> Result<Vec<Slot>, Error> {
        self.require_synced()?;
        self.pending_copies.clear();
        self.grow_solo_pool(rows)?;
        let max_nodes = if self.stateful { 32 } else { MAX_TREE_NODES };
        if rows.len() > max_nodes {
            return Err(Error::Rows);
        }
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let mut b = self.row_bucket_ctx();
        b.cap = b.cap.min(MAX_TREE_NODES);
        let (mut sizes, [filled, wanted]) = launch_of(rows, &all, self.slots, self.context, b);
        let peek = self.stateful;
        let ins = &self.graph.entries[entry].inputs;
        let slots_port = ins.iter().position(|p| p.role == Role::Slots);
        if let Some(v) = &mut self.verified {
            v.stale = true;
        }
        if peek {
            sizes.push((PEEK, 1));
        }
        let parents = if self.stateful {
            self.agree_prep(validate_tree_parents(rows, tree_meta))?
        } else {
            parents_from_meta(tree_meta, rows.len())
        };
        let row_at = |i: usize| rows[i.min(rows.len() - 1)];
        let column = |of: fn(&Row) -> u32| {
            let data: Vec<u32> = (0..filled).map(|i| of(&row_at(i))).collect();
            Tensor::u32(vec![filled], data)
        };
        let feeds_res = (|| -> Result<(Vec<Tensor>, Vec<usize>), Error> {
            let mut feeds = Vec::new();
            let mut ple_feeds = Vec::new();
            for port in &self.graph.entries[entry].inputs {
                let feed = match port.role {
                    Role::Tokens => column(|r| r.token),
                    Role::Positions => column(|r| r.position),
                    Role::Slots => column(|r| r.slot),
                    Role::RopePositions => Tensor::u32(vec![filled], pad_rows(rope_pos, 1, filled)),
                    Role::TreeMeta => Tensor::u32(vec![filled, 3], pad_rows(tree_meta, 3, filled)),
                    Role::TreeParents => Tensor::u32(vec![filled], pad_rows(&parents, 1, filled)),
                    Role::Picks => {
                        let tail = (rows.len() - 1) as u32;
                        let picked = all.iter().copied().chain(std::iter::repeat(tail));
                        Tensor::u32(vec![wanted], picked.take(wanted).collect())
                    }
                    Role::Allowed => {
                        let words = self.words.ok_or(Error::Mask)?;
                        Tensor::u32(vec![wanted, words], vec![u32::MAX; wanted * words])
                    }
                    role @ Role::Ple => {
                        if self.ple.is_none() {
                            return Err(Error::Port { entry, role });
                        }
                        ple_feeds.push(feeds.len());
                        Tensor::f32(vec![], Vec::new())
                    }
                    Role::Mrope | Role::Visual | Role::VisualMask => {
                        visual::fill_port(&self.graph, port, &self.slot_visual, rows, filled, None)
                    }
                    role => return Err(Error::Port { entry, role }),
                };
                feeds.push(feed);
            }
            Ok((feeds, ple_feeds))
        })();
        let (mut feeds, ple_feeds) = self.agree_prep(feeds_res)?;
        let wants = Wants::roles(&self.graph, entry, roles);
        let start = Instant::now();
        let planned_res = self
            .plans
            .wanting_shared(
                &self.graph,
                entry,
                wants,
                &sizes,
                &[Context, Segments],
                &self.device,
            )
            .map_err(Error::from);
        let (plan, bound) = self.agree_prep(planned_res)?;
        let outputs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
        let tables = (plan.table, plan.index_table);
        let prep = (|| -> Result<(), Error> {
            self.runner.replan_shared(plan)?;
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let _ = self.feed_with_ple(
                &ple_feeds,
                &[],
                &[],
                0,
                rows,
                filled,
                None,
                None,
                &mut feeds,
            )?;
            Ok(())
        })();
        self.agree_prep(prep)?;
        let ran = tessera_run::slice::start_slice(&mut *self.runner, bound, outputs, 1);
        let out = match self.agree_prep(ran.map_err(Error::from))? {
            tessera_run::SliceOut::Done(out) => out,
            tessera_run::SliceOut::Pending(_) => unreachable!("single slice never suspends"),
        };
        self.verified = peek.then(|| crate::target::Verified {
            rows: rows.len(),
            filled,
            solo: rows.iter().all(|r| r.slot == 0),
            stale: false,
            slots_port,
            slots: rows.iter().map(|r| r.slot).collect(),
        });
        self.runner
            .note("engine: tree_verify", start.elapsed().as_secs_f64());
        Ok(out)
    }

    /// Compacts rank-local KV rows. Multi-rank callers must run lockstep.
    pub fn compact_kv(
        &mut self,
        slots: &[u32],
        src_pos: &[u32],
        dst_pos: &[u32],
    ) -> Result<(), Error> {
        self.require_synced()?;
        let entry = self.compact.ok_or(Error::Rows)?;
        if src_pos.len() != slots.len() || dst_pos.len() != slots.len() {
            return Err(Error::Rows);
        }
        if slots.is_empty() {
            return Ok(());
        }
        for i in 0..slots.len() {
            if slots[i] == u32::MAX {
                continue;
            }
            if slots[i] as usize >= self.slots
                || src_pos[i] as usize >= self.context
                || dst_pos[i] as usize >= self.context
            {
                return Err(Error::RowPlace);
            }
        }
        let filled = self.row_bucket_ctx().rows(slots.len()).max(slots.len());
        let pad = |src: &[u32], fill| {
            let mut out = Vec::with_capacity(filled);
            out.extend_from_slice(src);
            out.resize(filled, fill);
            Tensor::u32(vec![filled], out)
        };
        let mut feeds = Vec::with_capacity(3);
        for port in &self.graph.entries[entry].inputs {
            feeds.push(match port.role {
                Role::Slots => pad(slots, u32::MAX),
                Role::CompactSrc => pad(src_pos, 0),
                Role::CompactDst => pad(dst_pos, 0),
                role => return Err(Error::Port { entry, role }),
            });
        }
        let sizes = [
            (Seqs, self.slots as u64),
            (Rows, filled as u64),
            (Context, self.context as u64),
        ];
        let start = Instant::now();
        let planned = self
            .plans
            .wanting_shared(&self.graph, entry, Wants::NONE, &sizes, &[], &self.device)
            .map_err(Error::from);
        let (plan, bound) = self.agree_prep(planned)?;
        if let Some(v) = &mut self.verified {
            v.stale = true;
        }
        let tables = (plan.table, plan.index_table);
        self.invalidate_bias_upload();
        self.invalidate_allow_ones();
        let prep = (|| -> Result<(), Error> {
            self.runner.replan_shared(plan)?;
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            self.runner.feed(&views)?;
            let _ = tessera_run::slice::start_slice(&mut *self.runner, bound, Vec::new(), 1)?;
            Ok(())
        })();
        self.agree_prep(prep)?;
        self.runner
            .note("engine: compact_kv", start.elapsed().as_secs_f64());
        self.report();
        Ok(())
    }
}
