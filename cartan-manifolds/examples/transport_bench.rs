//! Read one ambient dimension followed by p, q, and v per line.
//! Report batched timings for both APIs, then test a known rotation.
use cartan_core::ParallelTransport;
use cartan_manifolds::Sphere;
use nalgebra::SVector;
use std::{hint::black_box as bb, io, time::Instant};

/// Warm up first. Keep the inputs and result opaque on every call.
fn timed<T>(mut f: impl FnMut() -> T) -> [f64; 3] {
    for _ in 0..1000 {
        bb(f());
    }
    let mut samples = [0.0; 201];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..32768 {
            bb(f());
        }
        *sample = start.elapsed().as_nanos() as f64 / 32768.0;
    }
    samples.sort_by(f64::total_cmp);
    [samples[50], samples[100], samples[150]]
}

/// Reject malformed fixtures and any disagreement between the two APIs.
fn bench<const N: usize>(x: &[f64]) {
    assert_eq!(x.len(), 3 * N);
    let m = Sphere::<N>;
    let p = SVector::<f64, N>::from_column_slice(&x[..N]);
    let q = SVector::<f64, N>::from_column_slice(&x[N..2 * N]);
    let v = SVector::<f64, N>::from_column_slice(&x[2 * N..]);
    let t = m.transport(&p, &q, &v).unwrap();
    let mut y = v;
    for round in 0..5 {
        let a = timed(|| m.transport(bb(&p), bb(&q), bb(&v)).unwrap());
        let b = timed(|| {
            m.transport_into(bb(&p), bb(&q), bb(&v), bb(&mut y))
                .unwrap()
        });
        assert!((y - t).norm() < 1e-12);
        println!("timing {N} {round} {a:?} {b:?}");
    }
    println!("values {N} {:?} {:?}", t.as_slice(), y.as_slice());
}

fn main() {
    for line in io::stdin().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let n = fields.next().unwrap();
        let x: Vec<f64> = fields.map(|s| s.parse().unwrap()).collect();
        match n {
            "3" => bench::<3>(&x),
            "10" => bench::<10>(&x),
            "50" => bench::<50>(&x),
            _ => panic!("unsupported dimension"),
        }
    }
    // On the equator, transport rotates the y direction and fixes z.
    let p = SVector::<f64, 3>::x();
    let v = SVector::<f64, 3>::new(0.0, 0.6, 0.8);
    for k in 0..=8 {
        let gap = 10f64.powi(-k);
        let q = SVector::<f64, 3>::new(-gap.cos(), gap.sin(), 0.0);
        let expected = SVector::<f64, 3>::new(-0.6 * gap.sin(), -0.6 * gap.cos(), 0.8);
        match Sphere::<3>.transport(&p, &q, &v) {
            Ok(t) => println!(
                "gap {gap:e} {:e} {:e}",
                (t - expected).norm(),
                t.dot(&q).abs()
            ),
            Err(_) => println!("gap {gap:e} rejected"),
        }
    }
}
