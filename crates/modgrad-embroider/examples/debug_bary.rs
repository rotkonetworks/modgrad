use modgrad_embroider::barycentric::barycentric_discretize;
fn main() {
    let atoms = barycentric_discretize(&vec![2.0; 11], 1.0, 1.0);
    println!("n={} atoms={:?}", atoms.len(), atoms);
    let atoms = barycentric_discretize(&[1.0, 2.0], 1.0, 1.0);
    println!("ramp: {:?}", atoms);
    let atoms = barycentric_discretize(&[1.0, 1.0], 1.0, 10.0);
    println!("single: {:?}", atoms);
}
