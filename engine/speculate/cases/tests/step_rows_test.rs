//! Tests of answer steps with a bounded count of rows.

use tessera_speculate_cases::testing::step_rows;

#[test]
fn crowds_fit_steps() {
    step_rows::crowds_fit_steps();
}

#[test]
fn names_fit_steps() {
    step_rows::names_fit_steps();
}

#[test]
fn small_steps_answer_alike() {
    step_rows::small_steps_answer_alike();
}

#[test]
fn ranks_cut_alike() {
    step_rows::ranks_cut_alike();
}

#[test]
fn ranks_go_on_alike() {
    step_rows::ranks_go_on_alike();
}

#[test]
fn rows_left_are_sound() {
    step_rows::rows_left_are_sound();
}
