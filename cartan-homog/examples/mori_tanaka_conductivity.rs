fn main() {
    use cartan_homog::{MoriTanaka, Order2, Phase, Rve, Scheme, SchemeOpts, Sphere, TensorOrder};
    use std::sync::Arc;

    let mut rve = Rve::<Order2>::new();
    rve.add_phase(Phase {
        name: "MATRIX".into(),
        shape: Arc::new(Sphere),
        property: Order2::scalar(1.0), // k = 1
        fraction: 0.8,
    });
    rve.add_phase(Phase {
        name: "INCLUSION".into(),
        shape: Arc::new(Sphere),
        property: Order2::scalar(5.0), // k = 5
        fraction: 0.2,
    });
    rve.set_matrix("MATRIX");

    let k_eff = MoriTanaka.homogenize(&rve, &SchemeOpts::default()).unwrap();
    println!("k_eff = {:?}", k_eff.tensor);
}
