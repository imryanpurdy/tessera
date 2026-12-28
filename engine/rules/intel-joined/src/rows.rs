//! Appends: which rows go where, and in which form.

use tessera_codegen::kept::Layout;
use tessera_graph::{DType, Op, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{Arg, Step, T, Term, Tree};

/// Rows of one append and the kept rows they fill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rows {
    pub rows: usize,
    pub width: usize,
    pub slots: usize,
    pub context: usize,
    pub kept: &'static dyn Layout,
    /// Whether attention reads picked rows only.
    pub sparse: bool,
}

/// An append this crate can write.
pub(crate) struct Append {
    pub to: Rows,
    pub src: T,
    /// The slots and positions it writes to.
    pub by: [T; 2],
    pub input: &'static dyn Stored,
    pub output: &'static dyn Stored,
}

/// Whether a matmul makes `at`, not a norm or rotation.
pub(crate) fn from_matmul(tree: &Tree, mut at: T) -> bool {
    loop {
        let node = tree.node(at);
        at = match node.term {
            Term::Op(Op::Matmul) => return true,
            // Many rows are split over the cards, then gathered.
            Term::Op(Op::View(View::Reshape(_))) | Term::Stage(Stage::GatherRows) => node.args[0],
            _ => return false,
        }
    }
}

/// Whether kernels here load and store `form`.
fn known(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16" | "fp8")
}

impl Append {
    /// The append at `at`, when its rows are plain.
    pub fn at(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Append(index)) = node.term else {
            return None;
        };
        let (_, kept, context) = tree.kept_layout(index)?;
        let &[src, slots, positions] = node.args.as_slice() else {
            return None;
        };
        let rows = tree.elements(slots);
        let width = node.shape.get(2..)?.iter().product();
        let ids = |t: T| tree.node(t).form.dtype() == DType::U32 && tree.elements(t) == rows;
        if rows == 0 || !ids(slots) || !ids(positions) || tree.elements(src) != rows * width {
            return None;
        }
        let (input, output) = (plain(tree.node(src).form), writable(node.form));
        (known(input) && known(output)).then_some(Self {
            to: Rows {
                rows,
                width,
                slots: node.shape[0],
                context,
                kept,
                sparse: tree.is_sparse_kept(index),
            },
            src,
            by: [slots, positions],
            input,
            output,
        })
    }
}

impl Rows {
    /// The page table, when this layout has one.
    pub fn table(&self, step: &Step) -> Option<Arg> {
        step.kept_for(self.kept, !self.sparse)
    }

    /// The scalars this layout reads, last in every launch.
    pub fn scalars(&self) -> impl Iterator<Item = Arg> {
        let values = self.kept.values(self.slots, self.context);
        values.into_iter().map(|v| Arg::count(v as usize))
    }
}
