//! Panics that the tests of the panic guard raise. Only with the feature `trial`.
#![cfg(feature = "trial")]

#[unsafe(no_mangle)]
pub extern "C" fn gr_trial_panic(kind: u32, below: extern "C" fn()) -> u32 {
    let v = vec![1u32, 2, 3];
    match kind {
        0 => v[v.len() + 7],
        1 => panic!("a Rattle panic"),
        2 => deep(1),
        3 => 100 / (v.len() as u32 - 3),
        4 => u32::MAX - 5 + v.iter().sum::<u32>(),
        _ => { below(); 0 }
    }
}

fn deep(n: u32) -> u32 {
    let mut room = [n; 1000];
    room[n as usize % 1000] += deep(n + 1);
    room[7]
}
