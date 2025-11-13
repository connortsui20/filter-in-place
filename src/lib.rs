pub fn foo() {
    assert!(is_x86_feature_detected!("avx512f"));
    assert!(is_x86_feature_detected!("avx512vbmi2"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        foo()
    }
}
