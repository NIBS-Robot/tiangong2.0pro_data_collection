#!/usr/bin/env python3
"""
Make files in DigitalOcean Spaces publicly accessible
"""

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError
import argparse


def make_public(space_name, access_key, secret_key, prefix="", region="nyc3"):
    """Make files in DigitalOcean Space publicly accessible"""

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
        # List all objects with the prefix
        paginator = client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=space_name, Prefix=prefix)

        file_count = 0
        for page in page_iterator:
            if "Contents" in page:
                for obj in page["Contents"]:
                    key = obj["Key"]
                    try:
                        # Make the object publicly readable
                        client.put_object_acl(
                            Bucket=space_name, Key=key, ACL="public-read"
                        )
                        print(f"Made public: {key}")
                        file_count += 1
                    except ClientError as e:
                        print(f"Failed to make public: {key} - {e}")

        print(f"\nMade {file_count} files publicly accessible")
        print(f"Files are now accessible at:")
        print(f"https://{space_name}.{region}.digitaloceanspaces.com/{prefix}")

    except ClientError as e:
        print(f"Error: {e}")
    except NoCredentialsError:
        print("No credentials provided")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Make DigitalOcean Spaces files public"
    )
    parser.add_argument("space_name", help="Space name")
    parser.add_argument("access_key", help="Access key")
    parser.add_argument("secret_key", help="Secret key")
    parser.add_argument("--region", default="nyc3", help="Region (default: nyc3)")
    parser.add_argument("--prefix", default="", help="Prefix to make public")

    args = parser.parse_args()

    print("⚠️  WARNING: This will make files publicly accessible on the internet!")
    print("⚠️  Anyone with the URL will be able to download these files!")
    confirmation = input("Are you sure you want to continue? (yes/no): ")

    if confirmation.lower() == "yes":
        make_public(
            args.space_name, args.access_key, args.secret_key, args.prefix, args.region
        )
    else:
        print("Operation cancelled.")
