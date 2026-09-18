#[cfg(test)]
mod tests {
    #[test]
    fn test_otel_setup_module_compiles() {
        // This test just verifies that the setup module can be imported
        // We don't call setup_logging to avoid global subscriber conflicts
        assert!(true);
    }
}
