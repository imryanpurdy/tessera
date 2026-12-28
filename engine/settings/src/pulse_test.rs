use crate::pulse::Pulse;
use std::sync::mpsc::channel;
use std::time::Duration;

#[test]
fn halt_holds_loops() {
    static P: Pulse = Pulse::new();
    assert!(P.halt(), "no loop runs");
    P.rest(|| ());
    static Q: Pulse = Pulse::new();
    let ((ask, asked), (tell, told)) = (channel(), channel());
    std::thread::spawn(move || {
        let _loop = Q.looping();
        while tell.send(Q.rest(|| asked.recv())).is_ok() {}
    });
    ask.send(1).unwrap();
    assert_eq!(told.recv(), Ok(Ok(1)));
    while !Q.halt() {
        std::thread::yield_now();
    }
    // Neither a job nor a closed queue lets it out.
    ask.send(2).unwrap();
    drop(ask);
    assert!(told.recv_timeout(Duration::from_millis(200)).is_err());
}
