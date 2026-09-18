#!/usr/bin/env python3
"""
Generate signed URLs for temporary access to DigitalOcean Spaces files
"""

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError
import argparse


def generate_signed_urls(
    space_name, access_key, secret_key, prefix="", region="nyc3", expiration=3600
):
    """Generate signed URLs for files in DigitalOcean Space"""

    # Configure client
    endpoint_url = f"https://{region}.digitaloceanspaces.com"

    session = boto3.session.Session()
    client = session.client(
        "s3",
        region_name=region,
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(retries={"max_attempts": 3}),
    )

    try:
        # List objects with the prefix
        paginator = client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=space_name, Prefix=prefix)

        print(f"Generating signed URLs (valid for {expiration // 3600} hours):")
        print("=" * 80)

        file_count = 0
        for page in page_iterator:
            if "Contents" in page:
                for obj in page["Contents"]:
                    key = obj["Key"]
                    try:
                        # Generate signed URL
                        signed_url = client.generate_presigned_url(
                            "get_object",
                            Params={"Bucket": space_name, "Key": key},
                            ExpiresIn=expiration,
                        )
                        print(f"{key}")
                        print(f"  URL: {signed_url}")
                        print()
                        file_count += 1

                        # Limit output for large datasets
                        if file_count >= 10:
                            remaining = sum(
                                1
                                for page in page_iterator
                                for obj in page.get("Contents", [])
                            )
                            if remaining > 0:
                                print(
                                    f"... and {remaining} more files (use --limit to see more)"
                                )
                            break

                    except ClientError as e:
                        print(f"Failed to generate URL for {key}: {e}")

        print(f"\nGenerated signed URLs for {min(file_count, 10)} files")
        print(f"URLs are valid for {expiration // 3600} hours")

    except ClientError as e:
        print(f"Error: {e}")
    except NoCredentialsError:
        print("No credentials provided")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate signed URLs for DigitalOcean Spaces files"
    )
    parser.add_argument("space_name", help="Space name")
    parser.add_argument("access_key", help="Access key")
    parser.add_argument("secret_key", help="Secret key")
    parser.add_argument("--region", default="nyc3", help="Region (default: nyc3)")
    parser.add_argument("--prefix", default="", help="Prefix to generate URLs for")
    parser.add_argument(
        "--expiration",
        type=int,
        default=3600,
        help="URL expiration in seconds (default: 3600 = 1 hour)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of URLs to generate (default: 10)",
    )

    args = parser.parse_args()

    generate_signed_urls(
        args.space_name,
        args.access_key,
        args.secret_key,
        args.prefix,
        args.region,
        args.expiration,
    )
