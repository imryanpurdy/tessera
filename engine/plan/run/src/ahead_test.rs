use crate::ahead::border;
use crate::testing::{host, layered_plan, lockstep};
use crate::{Ahead, Base, Error, Run, run_ahead};
use std::ops::Range;
use tessera_lower::{Plan, Precision};
use tessera_mem::Tensor;

/// The calls to a test's runner.
#[derive(Clone, Debug, PartialEq)]
enum Asked {
    Submit(Range<usize>),
    Queue(Range<usize>),
    Mark,
    Reach(u64),
}

/// A host runner that notes what it is asked.
struct Noted {
    inner: Box<dyn Run>,
    asked: Vec<Asked>,
    ahead: bool,
    fails: bool,
}

impl Run for Noted {
    fn base(&self) -> &Base {
        self.inner.base()
    }
    fn base_mut(&mut self) -> &mut Base {
        self.inner.base_mut()
    }
    fn replan(&mut self, plan: &Plan) -> Result<(), Error> {
        self.inner.replan(plan)
    }
    fn submit(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.asked.push(Asked::Submit(steps.clone()));
        self.inner.submit(steps)
    }
    fn queue(&mut self, steps: Range<usize>) -> Result<(), Error> {
        self.asked.push(Asked::Queue(steps.clone()));
        self.inner.submit(steps)
    }
    fn repeat(&mut self, step: usize, times: usize) -> Result<f64, Error> {
        self.inner.repeat(step, times)
    }
    fn device(&self) -> String {
        self.inner.device()
    }
    fn platform(&self) -> tessera_gpukit::Platform {
        self.inner.platform()
    }
    fn precision(&self) -> Precision {
        self.inner.precision()
    }
    fn ahead(&mut self) -> Option<&mut dyn Ahead> {
        let on = self.ahead;
        on.then_some(self as &mut dyn Ahead)
    }
}

impl Ahead for Noted {
    fn order(&mut self, _: bool) {}
    fn mark(&mut self) -> Result<u64, Error> {
        self.asked.push(Asked::Mark);
        Ok(self.asked.len() as u64)
    }
    fn reach(&mut self, mark: u64) -> Result<(), Error> {
        self.asked.push(Asked::Reach(mark));
        (!self.fails).then_some(()).ok_or(Error::RankOrder)
    }
}

fn open(plan: &Plan) -> Noted {
    let mut inner = lockstep(plan.clone(), &host()).unwrap();
    let input = Tensor::f32(vec![16], (0..16).map(|i| i as f32 - 3.5).collect());
    inner.feed(&[input.view()]).unwrap();
    Noted {
        inner,
        asked: Vec::new(),
        ahead: true,
        fails: false,
    }
}

#[test]
fn borders_leave_a_part() {
    // Eight layers of two steps, alike in size.
    let plan = layered_plan(8, 16, 0.5);
    let at = [2, 4, 8, 64].map(|parts| border(&plan, parts));
    assert_eq!(at, [Some(8), Some(12), Some(14), Some(14)]);
    // Without a second layer there is no border.
    assert_eq!(border(&layered_plan(1, 16, 0.5), 4), None);
}

#[test]
fn last_part_keeps_running() {
    let plan = layered_plan(8, 16, 0.5);
    let out = plan.outputs[0].slot;
    let mut whole = open(&plan);
    whole.submit(plan.forward()).unwrap();
    let mut noted = open(&plan);
    assert!(run_ahead(&mut noted, 4).unwrap());
    let parts = [Asked::Queue(0..12), Asked::Mark, Asked::Queue(12..16)];
    let ends = [Asked::Mark, Asked::Reach(2)];
    assert_eq!(noted.asked, [&parts[..], &ends[..]].concat());
    assert_eq!(noted.read(out).unwrap(), whole.read(out).unwrap());
    // A failed wait fails the launch.
    let mut failing = open(&plan);
    failing.fails = true;
    let failed = run_ahead(&mut failing, 4);
    assert!(matches!(failed, Err(Error::RankOrder)));
}

/// Where the host must not go on, launches wait.
#[test]
fn whole_launches_wait() {
    let layers = layered_plan(8, 16, 0.5);
    let single = layered_plan(1, 16, 0.5);
    let asked = |plan: &Plan, parts, with: &dyn Fn(&mut Noted)| {
        let mut noted = open(plan);
        with(&mut noted);
        assert!(!run_ahead(&mut noted, parts).unwrap());
        assert_eq!(noted.asked, [Asked::Submit(plan.forward())]);
    };
    asked(&layers, 1, &|_| ());
    asked(&single, 4, &|_| ());
    asked(&layers, 4, &|noted| noted.ahead = false);
    asked(&layers, 4, &|noted| noted.profiling(true));
}
