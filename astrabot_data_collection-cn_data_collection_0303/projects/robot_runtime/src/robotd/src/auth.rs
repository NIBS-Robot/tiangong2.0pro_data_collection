use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Configuration and provider for authentication - handles both config loading and token generation
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AuthConfig {
    pub provider: AuthProvider,
}

/// Authentication provider enum that handles both configuration and token generation
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AuthProvider {
    TokenServer(TokenServerProvider),
    Mothership(MothershipProvider),
}

/// Token server authentication provider
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TokenServerProvider {
    pub server_ip: String,
    pub token_port: String,
    pub identity: String,
    pub room_name: String,
}

/// Mothership server authentication provider
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MothershipProvider {
    pub mothership_url: String,
    pub username: String,
    pub password: String,
    pub fleet_id: String,
    pub robot_id: String,
}

impl AuthConfig {
    /// Load authentication configuration from a JSON file
    pub fn from_json_file(path: &str) -> Result<Self> {
        let config_content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read auth config file: {path}"))?;

        let config: AuthConfig = Self::from_json_str(&config_content)
            .with_context(|| format!("Failed to parse auth config from JSON: {path}"))?;

        Ok(config)
    }

    /// Load authentication configuration from a JSON string
    pub fn from_json_str(json: &str) -> Result<Self> {
        let config: AuthConfig =
            serde_json::from_str(json).context("Failed to parse auth config from JSON string")?;

        Ok(config)
    }

    /// Load authentication configuration from a serde_json::Value
    /// This is useful when the auth config is a nested object within a larger JSON structure
    pub fn from_json_value(value: serde_json::Value) -> Result<Self> {
        let config: AuthConfig =
            serde_json::from_value(value).context("Failed to parse auth config from JSON value")?;

        Ok(config)
    }

    /// Get a LiveKit token using the configured authentication provider
    pub async fn get_livekit_token(&self) -> Result<String> {
        self.provider.get_livekit_token().await
    }

    /// Legacy method for loading auth config from environment variables
    /// Supports both old and new environment variable naming schemes for backward compatibility
    pub fn from_env() -> Result<Self> {
        // Try to determine provider type from environment
        let provider_type =
            std::env::var("AUTH_PROVIDER_TYPE").unwrap_or_else(|_| "token_server".to_string());

        let provider = match provider_type.as_str() {
            "token_server" => {
                // Support both old and new environment variable names
                let server_ip = std::env::var("LIVEKIT_SERVER_IP")
                    .or_else(|_| std::env::var("TOKEN_SERVER_IP"))
                    .with_context(|| {
                        "LIVEKIT_SERVER_IP or TOKEN_SERVER_IP environment variable not set"
                    })?;

                let token_port = std::env::var("LIVEKIT_TOKEN_PORT")
                    .or_else(|_| std::env::var("TOKEN_SERVER_PORT"))
                    .with_context(|| {
                        "LIVEKIT_TOKEN_PORT or TOKEN_SERVER_PORT environment variable not set"
                    })?;

                let identity = std::env::var("LIVEKIT_IDENTITY")
                    .or_else(|_| std::env::var("ROBOT_IDENTITY"))
                    .with_context(|| {
                        "LIVEKIT_IDENTITY or ROBOT_IDENTITY environment variable not set"
                    })?;

                let room_name = std::env::var("LIVEKIT_ROOM_NAME")
                    .or_else(|_| std::env::var("ROOM_NAME"))
                    .with_context(|| {
                        "LIVEKIT_ROOM_NAME or ROOM_NAME environment variable not set"
                    })?;

                AuthProvider::TokenServer(TokenServerProvider {
                    server_ip,
                    token_port,
                    identity,
                    room_name,
                })
            }
            "mothership" => {
                let mothership_url = std::env::var("MOTHERSHIP_URL")
                    .with_context(|| "MOTHERSHIP_URL environment variable not set")?;
                let username = std::env::var("MOTHERSHIP_USERNAME")
                    .with_context(|| "MOTHERSHIP_USERNAME environment variable not set")?;
                let password = std::env::var("MOTHERSHIP_PASSWORD")
                    .with_context(|| "MOTHERSHIP_PASSWORD environment variable not set")?;
                let fleet_id = std::env::var("FLEET_ID")
                    .with_context(|| "FLEET_ID environment variable not set")?;
                let robot_id = std::env::var("ROBOT_ID")
                    .with_context(|| "ROBOT_ID environment variable not set")?;

                AuthProvider::Mothership(MothershipProvider {
                    mothership_url,
                    username,
                    password,
                    fleet_id,
                    robot_id,
                })
            }
            _ => {
                return Err(anyhow::anyhow!(
                    "Unknown auth provider type: {}",
                    provider_type
                ))
            }
        };

        Ok(AuthConfig { provider })
    }
}

impl AuthProvider {
    /// Authenticate and get a LiveKit token
    pub async fn get_livekit_token(&self) -> Result<String> {
        match self {
            AuthProvider::TokenServer(provider) => provider.get_livekit_token().await,
            AuthProvider::Mothership(provider) => provider.get_livekit_token().await,
        }
    }
}

impl TokenServerProvider {
    pub fn new(server_ip: String, token_port: String, identity: String, room_name: String) -> Self {
        Self {
            server_ip,
            token_port,
            identity,
            room_name,
        }
    }

    fn token_url(&self) -> String {
        format!("http://{}:{}/token", self.server_ip, self.token_port)
    }

    pub async fn get_livekit_token(&self) -> Result<String> {
        let token_url = self.token_url();

        let client = reqwest::Client::new();
        let response = client
            .post(&token_url)
            .json(&serde_json::json!({
                "identity": self.identity,
                "name": self.identity,
                "ttl": 12,
                "room": self.room_name
            }))
            .send()
            .await
            .context("Failed to send token request")?;

        if response.status().is_success() {
            let json_response: serde_json::Value = response
                .json()
                .await
                .context("Failed to parse token response")?;

            json_response["token"]
                .as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| anyhow::anyhow!("Token not found in response"))
        } else {
            let status = response.status();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            Err(anyhow::anyhow!(
                "Failed to get token: HTTP {} - {}",
                status,
                error_text
            ))
        }
    }
}

impl MothershipProvider {
    pub fn new(
        mothership_url: String,
        username: String,
        password: String,
        fleet_id: String,
        robot_id: String,
    ) -> Self {
        Self {
            mothership_url,
            username,
            password,
            fleet_id,
            robot_id,
        }
    }

    async fn authenticate(&self) -> Result<String> {
        let signin_url = format!("{}/auth/signin", self.mothership_url);
        let signin_request = MothershipSigninRequest {
            username: self.username.clone(),
            password: self.password.clone(),
        };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()?;

        let response = client
            .post(&signin_url)
            .header("Content-Type", "application/json")
            .header("Authorization", "Bearer fake-key")
            .json(&signin_request)
            .send()
            .await
            .context("Failed to send signin request to mothership")?;

        if response.status().is_success() {
            let signin_response: MothershipSigninResponse = response
                .json()
                .await
                .context("Failed to parse mothership signin response")?;

            Ok(signin_response.token)
        } else {
            let status = response.status();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            Err(anyhow::anyhow!(
                "Failed to authenticate with mothership: HTTP {} - {}",
                status,
                error_text
            ))
        }
    }

    async fn get_robot_token(&self, auth_token: &str) -> Result<String> {
        let robot_url = format!(
            "{}/fleets/{}/robots/{}/token",
            self.mothership_url, self.fleet_id, self.robot_id
        );

        let robot_request = RobotTokenRequest { ttl_hours: 12 };

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()?;

        let response = client
            .post(&robot_url)
            .header("Content-Type", "application/json")
            .header("Authorization", format!("Bearer {auth_token}"))
            .json(&robot_request)
            .send()
            .await
            .context("Failed to send robot token request to mothership")?;

        if response.status().is_success() {
            let robot_response: serde_json::Value = response
                .json()
                .await
                .context("Failed to parse mothership robot response")?;

            let livekit_token = robot_response
                .get("token")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    anyhow::anyhow!("LiveKit token not found in mothership robot response")
                })?;

            Ok(livekit_token.to_string())
        } else {
            let status = response.status();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            Err(anyhow::anyhow!(
                "Failed to get robot token from mothership: HTTP {} - {}",
                status,
                error_text
            ))
        }
    }

    pub async fn get_livekit_token(&self) -> Result<String> {
        // First authenticate to get the API token
        let auth_token = self
            .authenticate()
            .await
            .context("Failed to authenticate with mothership")?;

        // Then use that token to get the LiveKit token for the robot
        let livekit_token = self
            .get_robot_token(&auth_token)
            .await
            .context("Failed to get LiveKit token from mothership")?;

        Ok(livekit_token)
    }
}

#[derive(Serialize)]
struct MothershipSigninRequest {
    username: String,
    password: String,
}

#[derive(Deserialize)]
struct MothershipSigninResponse {
    #[allow(dead_code)]
    id: String,
    #[allow(dead_code)]
    username: String,
    token: String,
    #[allow(dead_code)]
    refresh_token: String,
}

#[derive(Serialize)]
struct RobotTokenRequest {
    ttl_hours: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_server_config_deserialization() {
        let json = r#"
        {
            "provider": {
                "type": "token_server",
                "server_ip": "127.0.0.1",
                "token_port": "8080",
                "identity": "robot-001",
                "room_name": "main-room"
            }
        }
        "#;

        let config = AuthConfig::from_json_str(json).unwrap();

        match config.provider {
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
    fn test_mothership_config_deserialization() {
        let json = r#"
        {
            "provider": {
                "type": "mothership",
                "mothership_url": "https://api.mothership.com",
                "username": "robot_user",
                "password": "secret_password",
                "fleet_id": "fleet-123",
                "robot_id": "robot-456"
            }
        }
        "#;

        let config = AuthConfig::from_json_str(json).unwrap();

        match config.provider {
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
    fn test_config_serialization() {
        let config = AuthConfig {
            provider: AuthProvider::TokenServer(TokenServerProvider {
                server_ip: "192.168.1.100".to_string(),
                token_port: "9090".to_string(),
                identity: "test-robot".to_string(),
                room_name: "test-room".to_string(),
            }),
        };

        let json = serde_json::to_string_pretty(&config).unwrap();

        // Verify we can deserialize it back
        let deserialized = AuthConfig::from_json_str(&json).unwrap();

        match deserialized.provider {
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
    fn test_from_json_value_token_server() {
        let json_value = serde_json::json!({
            "provider": {
                "type": "token_server",
                "server_ip": "10.0.0.1",
                "token_port": "3000",
                "identity": "value-test-robot",
                "room_name": "value-test-room"
            }
        });

        let config = AuthConfig::from_json_value(json_value).unwrap();

        match config.provider {
            AuthProvider::TokenServer(token_provider) => {
                assert_eq!(token_provider.server_ip, "10.0.0.1");
                assert_eq!(token_provider.token_port, "3000");
                assert_eq!(token_provider.identity, "value-test-robot");
                assert_eq!(token_provider.room_name, "value-test-room");
            }
            _ => panic!("Expected TokenServer provider"),
        }
    }

    #[test]
    fn test_from_json_value_mothership() {
        let json_value = serde_json::json!({
            "provider": {
                "type": "mothership",
                "mothership_url": "https://test.mothership.io",
                "username": "value_test_user",
                "password": "value_test_pass",
                "fleet_id": "value-fleet-789",
                "robot_id": "value-robot-012"
            }
        });

        let config = AuthConfig::from_json_value(json_value).unwrap();

        match config.provider {
            AuthProvider::Mothership(mothership_provider) => {
                assert_eq!(
                    mothership_provider.mothership_url,
                    "https://test.mothership.io"
                );
                assert_eq!(mothership_provider.username, "value_test_user");
                assert_eq!(mothership_provider.password, "value_test_pass");
                assert_eq!(mothership_provider.fleet_id, "value-fleet-789");
                assert_eq!(mothership_provider.robot_id, "value-robot-012");
            }
            _ => panic!("Expected Mothership provider"),
        }
    }

    #[test]
    fn test_nested_config_extraction() {
        // This simulates extracting auth config from a larger configuration file
        let large_config = serde_json::json!({
            "service": {
                "name": "robot-daemon",
                "version": "1.0.0",
                "port": 8080
            },
            "auth": {
                "provider": {
                    "type": "token_server",
                    "server_ip": "192.168.100.50",
                    "token_port": "7777",
                    "identity": "nested-robot",
                    "room_name": "nested-room"
                }
            },
            "logging": {
                "level": "info",
                "file": "/var/log/robot.log"
            }
        });

        // Extract just the auth portion
        let auth_value = large_config.get("auth").unwrap().clone();
        let auth_config = AuthConfig::from_json_value(auth_value).unwrap();

        match &auth_config.provider {
            AuthProvider::TokenServer(token_provider) => {
                assert_eq!(token_provider.server_ip, "192.168.100.50");
                assert_eq!(token_provider.token_port, "7777");
                assert_eq!(token_provider.identity, "nested-robot");
                assert_eq!(token_provider.room_name, "nested-room");
            }
            _ => panic!("Expected TokenServer provider"),
        }
    }

    #[test]
    fn test_from_json_value_error_handling() {
        // Test invalid JSON structure
        let invalid_json = serde_json::json!({
            "provider": {
                "type": "invalid_type",
                "some_field": "some_value"
            }
        });

        let result = AuthConfig::from_json_value(invalid_json);
        assert!(result.is_err());

        // Test missing required fields
        let incomplete_json = serde_json::json!({
            "provider": {
                "type": "token_server",
                "server_ip": "127.0.0.1"
                // Missing required fields
            }
        });

        let result = AuthConfig::from_json_value(incomplete_json);
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_direct_token_generation() {
        // Test that we can directly call get_livekit_token on the config
        let config = AuthConfig {
            provider: AuthProvider::TokenServer(TokenServerProvider {
                server_ip: "127.0.0.1".to_string(),
                token_port: "8080".to_string(),
                identity: "test-robot".to_string(),
                room_name: "test-room".to_string(),
            }),
        };

        // This would normally make a network call, so we just verify the method exists
        // In a real test, you'd mock the HTTP client or use a test server
        let result = config.get_livekit_token().await;

        // We expect this to fail since there's no actual server running
        // But the important thing is that the API is simple and direct
        assert!(result.is_err());
    }
}
