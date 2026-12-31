use super::Coded;
use tessera_graph::{DType, EntryKind, Graph, Op, Role, Select, TensorType};
use tessera_lower::testing::{add_w, f32t, inp, push_entry};
use tessera_lower::{Device, Tree};
use tessera_testkit::graphs::push_node;

#[test]
fn pick_rejects_empty_shapes() {
    for [count, n, k] in [[0u64, 128, 128], [8, 0, 128], [8, 128, 0]] {
        let mut g = Graph::new(vec![]);
        let x_ty = f32t(vec![1u64.into(), 1u64.into(), k.into()]);
        let ids_ty = TensorType::new(vec![1u64.into(), 1u64.into()], DType::U32);
        let w_ty = f32t(vec![count.into(), n.into(), k.into()]);
        let (x, ids) = (inp(&mut g, 0, x_ty.clone()), inp(&mut g, 1, ids_ty.clone()));
        let w = add_w(&mut g, "w", w_ty);
        let pick_ty = f32t(vec![1u64.into(), 1u64.into(), n.into(), k.into()]);
        let pick = push_node(&mut g, Op::Select(Select::Gather), vec![w, ids], pick_ty);
        let out_ty = f32t(vec![1u64.into(), 1u64.into(), n.into()]);
        let out = push_node(&mut g, Op::Matmul, vec![x, pick], out_ty);
        let ins = [(Role::Tokens, &x_ty), (Role::Positions, &ids_ty)];
        push_entry(&mut g, EntryKind::Forward, &ins, &[out]);
        let dev = Device::default();
        let tree = Tree::new(&g, 0, &[], &dev.pins, dev.kept).unwrap();
        let args = [tree.of(x).unwrap(), tree.of(pick).unwrap()];
        assert!(
            Coded::pick(&tree, args, false, 1).is_none(),
            "{count} {n} {k}"
        );
    }
}
