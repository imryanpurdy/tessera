//! Helpers for validating and uploading packed or split weights.

use crate::Error;
use crate::run::Run;
use std::borrow::Cow;
use tessera_lower::form::Load;
use tessera_lower::{Loaded, Share, Slot};
use tessera_mem::{DType, View};

/// The slots of `weight` among `weights`.
pub(crate) fn loaded_of(weights: &[Loaded], weight: u32) -> Vec<Loaded> {
    weights
        .iter()
        .filter(|l| l.weight == weight)
        .copied()
        .collect()
}

/// Whether `slot` holds `dtype` values as they are.
pub(crate) fn plain(slot: Slot, dtype: DType) -> bool {
    let form = slot.form;
    form.block() == 1 && dtype == form.dtype() && form.bytes(1) == dtype.bytes()
}

/// `data` packed into `l`'s slot, failing past its bytes.
pub(crate) fn pack_checked(weight: u32, l: &Loaded, data: &View) -> Result<Vec<u8>, Error> {
    let (axes, dims) = l.slot.axes();
    let packed = l.slot.form.pack_shape(&axes[..dims], &data.to_f32()?);
    match packed.len() > l.bytes() {
        true => Err(Error::WeightSize {
            weight,
            form: l.slot.form.name(),
        }),
        false => Ok(packed),
    }
}

/// Float data for a weight split into file parts.
pub(crate) fn split_floats(weight: u32) -> Error {
    let (form, why) = ("floats", "a split weight takes its file");
    Error::WeightParts { weight, form, why }
}

/// Turns one expert of some rows and columns.
pub(crate) type Turn = fn(&[u8], &mut [u8], usize, usize);

/// How `slot` takes `mxfp4` experts, one at a time.
pub(crate) fn expert_turn(src: &dyn Load, slot: Slot) -> Option<Turn> {
    let (axes, dims) = slot.axes();
    if src.name() != "mxfp4" || dims != 3 {
        return None;
    }
    match slot.form.name() {
        "mxfp4p" if axes[2].is_multiple_of(32) => Some(tessera_mem::mxfp4p::repack_expert),
        "mxfp4_lines" if tessera_mem::mxfp4_lines::has_lines(axes[1], axes[2]) => {
            Some(tessera_mem::mxfp4_lines::repack_expert)
        }
        _ => None,
    }
}

/// Turns and uploads 3D `mxfp4` weights.
pub(crate) fn upload_turned<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    slot: Slot,
    bytes: &[u8],
    turn: Turn,
) -> Result<(), Error> {
    let (axes, _) = slot.axes();
    let (experts, rows, cols) = (axes[0], axes[1], axes[2]);
    let eb = tessera_mem::mxfp4p::expert_bytes(rows, cols);
    if bytes.len() != experts * eb {
        return Err(Error::WeightSize {
            weight,
            form: slot.form.name(),
        });
    }
    // Lines take longer to make, so four go together.
    let share = if slot.form.name() == "mxfp4_lines" {
        4
    } else {
        1
    };
    let mut scratch = vec![0u8; share * eb];
    for (at, some) in bytes.chunks(share * eb).enumerate() {
        let (first, rest) = some.split_at(eb);
        let (to, others) = scratch.split_at_mut(eb);
        std::thread::scope(|s| {
            for (from, to) in rest.chunks(eb).zip(others.chunks_mut(eb)) {
                s.spawn(move || turn(from, to, rows, cols));
            }
            turn(first, to, rows, cols);
        });
        (r.held_mut()).upload_at(slot, at * share * eb, &scratch[..some.len()])?;
    }
    Ok(())
}

/// Whether `slot`'s form can pack from another form.
pub(crate) fn can_pack_slot(slot: Slot) -> bool {
    if slot.form.packs() {
        return true;
    }
    if crate::held::is_var_weight(slot.form.name()) {
        let (axes, dims) = slot.axes();
        return dims == 2 && axes[1].is_multiple_of(tessera_mem::ec_mxfp8::CHUNK);
    }
    false
}

/// Packs `bytes` into `slot`'s form, losslessly from `mxfp8`.
pub(crate) fn pack_slot_from(form: &dyn Load, bytes: &[u8], slot: Slot) -> Vec<u8> {
    let (axes, dims) = slot.axes();
    if form.name() == "mxfp8" && crate::held::is_var_weight(slot.form.name()) && dims == 2 {
        return tessera_mem::ec_mxfp8::pack_mxfp8(bytes, axes[0], axes[1]);
    }
    let floats = form.unpack_all(bytes);
    slot.form.pack_shape(&axes[..dims], &floats)
}

/// Whether `bytes` match `slot`'s form and packed shape.
pub(crate) fn fits_slot(form: &dyn Load, slot: Slot, bytes: &[u8]) -> bool {
    let (axes, dims) = slot.axes();
    form.fits_shape(&axes[..dims], bytes)
}

/// Whether `bytes` match the whole unsliced weight for `slot`.
pub(crate) fn fits_whole(form: &dyn Load, slot: Slot, share: Share, bytes: &[u8]) -> bool {
    share
        .whole_axes(slot)
        .is_some_and(|(axes, dims)| form.fits_shape(&axes[..dims], bytes))
}

/// Uploads whole bytes into staged alternate-plan slots for `weight`.
pub(crate) fn load_extra_packed<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
) -> Result<(), Error> {
    let extra: Vec<Loaded> = (r.base().extra_weights.iter())
        .filter(|l| l.weight == weight)
        .copied()
        .collect();
    if extra.is_empty() {
        return Ok(());
    }
    if extra.iter().any(|l| l.part.is_some()) {
        let what = |why: &'static str| Error::WeightParts {
            weight,
            form: form.name(),
            why,
        };
        let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
        for l in extra {
            let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
            let into = l.slot.form;
            let data = match l.share {
                Some(share) if !fits_slot(into, l.slot, &split[at]) => Cow::Owned(
                    share
                        .slice(into, &split[at], l.slot.len)
                        .ok_or_else(|| what("an uneven cut"))?,
                ),
                _ => Cow::Borrowed(&*split[at]),
            };
            if !fits_slot(into, l.slot, &data) {
                let form = into.name();
                return Err(Error::WeightSize { weight, form });
            }
            r.held_mut().upload_held(weight, l.part, l.bytes(), &data)?;
        }
        return Ok(());
    }
    for l in extra {
        let slot = l.slot;
        let same = slot.form.name() == form.name();
        if !same && !can_pack_slot(slot) {
            let (form, into) = (form.name(), slot.form.name());
            return Err(Error::WeightInto { weight, form, into });
        }
        if same {
            if !fits_slot(form, slot, bytes) || bytes.len() > l.bytes() {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            r.upload_held_weight(weight, None, slot, l.bytes(), bytes)?;
            continue;
        }
        let packed = if crate::held::is_var_weight(slot.form.name()) {
            if !fits_slot(form, slot, bytes) {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            pack_slot_from(form, bytes, slot)
        } else {
            let floats = form.unpack_all(bytes);
            if floats.len() != slot.len {
                let form = form.name();
                return Err(Error::WeightSize { weight, form });
            }
            let (axes, dims) = slot.axes();
            slot.form.pack_shape(&axes[..dims], &floats)
        };
        if packed.len() > l.bytes() {
            let form = slot.form.name();
            return Err(Error::WeightSize { weight, form });
        }
        r.upload_held_weight(weight, None, slot, l.bytes(), &packed)?;
    }
    Ok(())
}

/// A file stored whole, split into its parts' slots.
pub(crate) fn parts<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &'static dyn Load,
    bytes: &[u8],
    loaded: &[Loaded],
) -> Result<(), Error> {
    let what = |why: &'static str| Error::WeightParts {
        weight,
        form: form.name(),
        why,
    };
    let split = form.split(bytes).ok_or_else(|| what("no parts"))?;
    for l in loaded {
        let at = l.part.ok_or_else(|| what("a whole slot beside parts"))? as usize;
        let into = l.slot.form;
        let data = match l.share {
            Some(share) if !fits_slot(into, l.slot, &split[at]) => Cow::Owned(
                share
                    .slice(into, &split[at], l.slot.len)
                    .ok_or_else(|| what("an uneven cut"))?,
            ),
            _ => Cow::Borrowed(&*split[at]),
        };
        if !fits_slot(into, l.slot, &data) {
            let form = into.name();
            return Err(Error::WeightSize { weight, form });
        }
        r.held_mut().upload(l.slot, &data)?;
    }
    Ok(())
}

/// A split the form cannot cut, decoded before the cut.
pub(crate) fn unpacked<R: Run + ?Sized>(
    r: &mut R,
    weight: u32,
    form: &dyn Load,
    bytes: &[u8],
    share: Share,
) -> Result<(), Error> {
    let all = form.unpack_all(bytes);
    let step = (share.whole * share.inner).max(1);
    let part_tensor;
    let part = if let Some([first0, count0, whole0]) = share.outer_axis {
        let per0 = all.len() / whole0.max(1);
        let outer_mid = per0 / step;
        let floats =
            tessera_mem::Tensor::f32(vec![whole0, outer_mid, share.whole, share.inner], all);
        part_tensor = floats;
        part_tensor
            .view()
            .slice(0, first0, count0)
            .slice(2, share.first, share.count)
    } else {
        let outer = all.len() / step;
        part_tensor = tessera_mem::Tensor::f32(vec![outer, share.whole, share.inner], all);
        part_tensor.view().slice(1, share.first, share.count)
    };
    let slots: Vec<Slot> = r
        .plan()
        .weights
        .iter()
        .filter(|l| l.weight == weight)
        .map(|l| l.slot)
        .collect();
    for slot in slots {
        if !can_pack_slot(slot) {
            return Err(Error::WeightSplit {
                weight,
                form: form.name(),
                axis: share.axis,
            });
        }
        if crate::held::is_var_weight(slot.form.name()) {
            let (axes, dims) = slot.axes();
            let packed = slot.form.pack_shape(&axes[..dims], &part.to_f32()?);
            r.upload_weight(weight, slot, &packed)?;
        } else {
            r.write(slot, part.clone())?;
        }
    }
    Ok(())
}
