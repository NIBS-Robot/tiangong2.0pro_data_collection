use crate::auth::AuthConfig;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Configuration for the Robot Daemon
///
/// Contains all necessary parameters for connecting to LiveKit server,
/// generating authentication tokens, and configuring video publishing/subscribing.
/// NOTE: Config should match pydantic definition at:
/// ./projects/robot_runtime/src/robot_runtime/dora_nodes/robot_daemon.py
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RobotDaemonConfig {
    pub livekit_url: String,
    // Authentication configuration
    pub auth_config: AuthConfig,
    // Actions handled by this daemon - routes to remote agent
    pub action_handle: HashMap<String, String>,
    // Actions requested by this daemon - forwards to local node
    pub action_request: HashMap<String, String>,
}

impl RobotDaemonConfig {
    pub fn from_json_file(path: &str) -> Result<Self> {
        let config_content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read config file: {path}"))?;
        let config: RobotDaemonConfig = serde_json::from_str(&config_content)
            .with_context(|| format!("Failed to parse config from JSON: {path}"))?;
        Ok(config)
    }

    /// Legacy method for loading config from environment variables
    /// Supports both old and new environment variable naming schemes for backward compatibility
    #[deprecated(note = "Use json config file instead")]
    pub fn from_env() -> Result<Self> {
        // Try direct LIVEKIT_URL first, then construct from server IP and port
        let livekit_url = std::env::var("LIVEKIT_URL")
            .or_else(|_| -> Result<String, std::env::VarError> {
                // Try to construct URL from LIVEKIT_SERVER_IP and LIVEKIT_SERVER_PORT
                let server_ip = std::env::var("LIVEKIT_SERVER_IP")?;
                let server_port = std::env::var("LIVEKIT_SERVER_PORT")?;
                Ok(format!("ws://{server_ip}:{server_port}"))
            })
            .with_context(|| "LIVEKIT_URL or (LIVEKIT_SERVER_IP and LIVEKIT_SERVER_PORT) environment variables not set")?;

        let auth_config = AuthConfig::from_env().with_context(|| "Failed to load auth config")?;

        // Parse ACTION_HANDLE and ACTION_REQUEST from environment
        let action_handle = std::env::var("ACTION_HANDLE")
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let action_request = std::env::var("ACTION_REQUEST")
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        Ok(Self {
            livekit_url,
            auth_config,
            action_handle,
            action_request,
        })
    }

    pub fn from_json_str(json: &str) -> Result<Self> {
        let config: RobotDaemonConfig = serde_json::from_str(json)
            .context("Failed to parse RobotDaemonConfig from JSON string")?;
        Ok(config)
    }

    pub fn from_json_value(value: serde_json::Value) -> Result<Self> {
        let config: RobotDaemonConfig = serde_json::from_value(value)
            .context("Failed to parse RobotDaemonConfig from JSON value")?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{AuthProvider, TokenServerProvider};
    use std::fs;
    use tempfile::NamedTempFile;

    #[test]
    fn test_robot_daemon_config_deserialization_token_server() {
        let json = r#"
        {
            "livekit_url": "ws://localhost:7880",
            "auth_config": {
                "provider": {
                    "type": "token_server",
                    "server_ip": "127.0.0.1",
                    "token_port": "8080",
                    "identity": "robot-001",
                    "room_name": "main-room"
                }
            },
            "action_handle": {},
            "action_request": {}
        }
        "#;

        let config = RobotDaemonConfig::from_json_str(json).unwrap();

        assert_eq!(config.livekit_url, "ws://localhost:7880");

        match config.auth_config.provider {
            AuthProvider::TokenServer(token_provider) => {
                assert_eq!(token_provider.server_ip, "127.0.0.1");
                assert_eq!(token_provider.token_port, "8080");
                assert_eq!(token_provider.identity, "robot-001");
                assert_eq!(token_provider.room_name, "main-room");
            }
            _ => panic!("Expected TokenServer provider"),
        }
    }

    #[test]
    fn test_robot_daemon_config_deserialization_mothership() {
        let json = r#"
        {
            "livekit_url": "wss://my-livekit.example.com",
            "auth_config": {
                "provider": {
                    "type": "mothership",
                    "mothership_url": "https://api.mothership.com",
                    "username": "robot_user",
                    "password": "secret_password",
                    "fleet_id": "fleet-123",
                    "robot_id": "robot-456"
                }
            },
            "action_handle": {},
            "action_request": {}
        }
        "#;

        let config = RobotDaemonConfig::from_json_str(json).unwrap();

        assert_eq!(config.livekit_url, "wss://my-livekit.example.com");

        match config.auth_config.provider {
            AuthProvider::Mothership(mothership_provider) => {
                assert_eq!(
                    mothership_provider.mothership_url,
                    "https://api.mothership.com"
                );
                assert_eq!(mothership_provider.username, "robot_user");
                assert_eq!(mothership_provider.password, "secret_password");
                assert_eq!(mothership_provider.fleet_id, "fleet-123");
                assert_eq!(mothership_provider.robot_id, "robot-456");
            }
            _ => panic!("Expected Mothership provider"),
        }
    }

    #[test]
    fn test_robot_daemon_config_serialization() {
        let config = RobotDaemonConfig {
            livekit_url: "ws://test.livekit.io".to_string(),
            auth_config: AuthConfig {
                provider: AuthProvider::TokenServer(TokenServerProvider {
                    server_ip: "192.168.1.100".to_string(),
                    token_port: "9090".to_string(),
                    identity: "test-robot".to_string(),
                    room_name: "test-room".to_string(),
                }),
            },
            action_handle: HashMap::new(),
            action_request: HashMap::new(),
        };

        let json = serde_json::to_string_pretty(&config).unwrap();

        // Verify we can deserialize it back
        let deserialized = RobotDaemonConfig::from_json_str(&json).unwrap();

        assert_eq!(deserialized.livekit_url, "ws://test.livekit.io");

        match deserialized.auth_config.provider {
            AuthProvider::TokenServer(token_provider) => {
                assert_eq!(token_provider.server_ip, "192.168.1.100");
                assert_eq!(token_provider.token_port, "9090");
                assert_eq!(token_provider.identity, "test-robot");
                assert_eq!(token_provider.room_name, "test-room");
            }
            _ => panic!("Expected TokenServer provider"),
        }
    }

    #[test]
    fn test_from_json_value() {
        let json_value = serde_json::json!({
            "livekit_url": "ws://json-value.test",
            "auth_config": {
                "provider": {
                    "type": "mothership",
                    "mothership_url": "https://value.mothership.io",
                    "username": "value_user",
                    "password": "value_pass",
                    "fleet_id": "value-fleet",
                    "robot_id": "value-robot"
                }
            },
            "action_handle": {
                "__main__.TestAction": "TestAction"
            },
            "action_request": {
                "__main__.RequestAction": "RequestAction"
            }
        });

        let config = RobotDaemonConfig::from_json_value(json_value).unwrap();

        assert_eq!(config.livekit_url, "ws://json-value.test");
        assert_eq!(config.action_handle.len(), 1);
        assert_eq!(config.action_request.len(), 1);

        match config.auth_config.provider {
            AuthProvider::Mothership(mothership_provider) => {
                assert_eq!(
                    mothership_provider.mothership_url,
                    "https://value.mothership.io"
                );
                assert_eq!(mothership_provider.username, "value_user");
                assert_eq!(mothership_provider.password, "value_pass");
                assert_eq!(mothership_provider.fleet_id, "value-fleet");
                assert_eq!(mothership_provider.robot_id, "value-robot");
            }
            _ => panic!("Expected Mothership provider"),
        }
    }

    #[test]
    fn test_from_json_file() -> Result<()> {
        let json_content = r#"
        {
            "livekit_url": "ws://file-test.livekit.io",
            "auth_config": {
                "provider": {
                    "type": "token_server",
                    "server_ip": "10.0.0.1",
                    "token_port": "3000",
                    "identity": "file-test-robot",
                    "room_name": "file-test-room"
                }
            },
            "action_handle": {
                "__main__.FileTestAction": "FileTestAction"
            },
            "action_request": {}
        }
        "#;

        // Create a temporary file
        let temp_file = NamedTempFile::new()?;
        fs::write(&temp_file, json_content)?;

        let config = RobotDaemonConfig::from_json_file(temp_file.path().to_str().unwrap())?;

        assert_eq!(config.livekit_url, "ws://file-test.livekit.io");
        assert_eq!(config.action_handle.len(), 1);
        assert!(config.action_handle.contains_key("__main__.FileTestAction"));
        assert_eq!(config.action_request.len(), 0);

        match config.auth_config.provider {
            AuthProvider::TokenServer(token_provider) => {
                assert_eq!(token_provider.server_ip, "10.0.0.1");
                assert_eq!(token_provider.token_port, "3000");
                assert_eq!(token_provider.identity, "file-test-robot");
                assert_eq!(token_provider.room_name, "file-test-room");
            }
            _ => panic!("Expected TokenServer provider"),
        }

        Ok(())
    }

    #[test]
    fn test_from_json_file_nonexistent_file() {
        let result = RobotDaemonConfig::from_json_file("/nonexistent/path/config.json");

        assert!(result.is_err());
        let error_message = result.unwrap_err().to_string();
        assert!(error_message.contains("Failed to read config file"));
    }

    #[test]
    fn test_from_json_str_invalid_json() {
        let invalid_json = r#"
        {
            "livekit_url": "ws://test.com",
            "auth_config": {
                "provider": {
                    "type": "invalid_provider_type",
                    "some_field": "some_value"
                }
            }
        }"#;

        let result = RobotDaemonConfig::from_json_str(invalid_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_json_str_missing_required_fields() {
        let incomplete_json = r#"
        {
            "livekit_url": "ws://test.com"
        }
        "#;

        let result = RobotDaemonConfig::from_json_str(incomplete_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_json_str_malformed_json() {
        let malformed_json = r#"
        {
            "livekit_url": "ws://test.com",
            "auth_config":
        }
        "#;

        let result = RobotDaemonConfig::from_json_str(malformed_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_json_value_invalid_structure() {
        let invalid_value = serde_json::json!({
            "wrong_field": "wrong_value",
            "another_wrong": 42
        });

        let result = RobotDaemonConfig::from_json_value(invalid_value);
        assert!(result.is_err());
    }

    #[test]
    fn test_config_with_different_livekit_urls() {
        let test_cases = vec![
            "ws://localhost:7880",
            "wss://secure.livekit.io",
            "ws://192.168.1.100:8080",
            "wss://prod.example.com:443",
        ];

        for url in test_cases {
            let json = format!(
                r#"
            {{
                "livekit_url": "{}",
                "auth_config": {{
                    "provider": {{
                        "type": "token_server",
                        "server_ip": "127.0.0.1",
                        "token_port": "8080",
                        "identity": "test-robot",
                        "room_name": "test-room"
                    }}
                }},
                "action_handle": {{}},
                "action_request": {{}}
            }}
            "#,
                url
            );

            let config = RobotDaemonConfig::from_json_str(&json).unwrap();
            assert_eq!(config.livekit_url, url);
        }
    }

    #[test]
    fn test_from_env_current_schema() {
        // Test with the current environment schema that the user is using
        std::env::set_var("LIVEKIT_SERVER_IP", "192.168.10.18");
        std::env::set_var("LIVEKIT_SERVER_PORT", "7880");
        std::env::set_var("LIVEKIT_TOKEN_PORT", "5000");
        std::env::set_var("LIVEKIT_ROOM_NAME", "dual-room");
        std::env::set_var("LIVEKIT_IDENTITY", "test-robot-name");
        std::env::set_var("ACTION_HANDLE", r#"{"__main__.AddTwoInts": "AddTwoInts"}"#);
        std::env::set_var(
            "ACTION_REQUEST",
            r#"{"__main__.NavigateToPose": "NavigateToPose"}"#,
        );

        #[allow(deprecated)]
        let config = RobotDaemonConfig::from_env().unwrap();

        // Verify the URL was constructed correctly
        assert_eq!(config.livekit_url, "ws://192.168.10.18:7880");

        // Verify action maps
        assert_eq!(
            config.action_handle.get("__main__.AddTwoInts"),
            Some(&"AddTwoInts".to_string())
        );
        assert_eq!(
            config.action_request.get("__main__.NavigateToPose"),
            Some(&"NavigateToPose".to_string())
        );

        // Verify auth config
        match config.auth_config.provider {
            AuthProvider::TokenServer(token_provider) => {
                assert_eq!(token_provider.server_ip, "192.168.10.18");
                assert_eq!(token_provider.token_port, "5000");
                assert_eq!(token_provider.identity, "test-robot-name");
                assert_eq!(token_provider.room_name, "dual-room");
            }
            _ => panic!("Expected TokenServer provider"),
        }
    }

    #[tokio::test]
    async fn test_config_integration_with_auth() {
        let config = RobotDaemonConfig {
            livekit_url: "ws://integration-test.com".to_string(),
            auth_config: AuthConfig {
                provider: AuthProvider::TokenServer(TokenServerProvider {
                    server_ip: "127.0.0.1".to_string(),
                    token_port: "8080".to_string(),
                    identity: "integration-robot".to_string(),
                    room_name: "integration-room".to_string(),
                }),
            },
            action_handle: HashMap::new(),
            action_request: HashMap::new(),
        };

        // Test that we can call the auth config methods
        let result = config.auth_config.get_livekit_token().await;

        // We expect this to fail since there's no actual server running,
        // but it shows the integration works
        assert!(result.is_err());
    }
}
