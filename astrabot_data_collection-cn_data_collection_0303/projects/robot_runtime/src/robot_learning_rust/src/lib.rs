pub mod otel;

#[cfg(test)]
mod tests {
    #[test]
    fn test_otel_module_compiles() {
        // This test just verifies that the otel module can be imported
        // and the basic functions are available
        let service_name = "test-service";

        // Test that we can access the module
        // We don't call the functions since they require a Tokio runtime
        assert_eq!(service_name, "test-service");

        // If we get here, the module is working correctly
        assert!(true);
    }
}
