#!/usr/bin/env python3
"""
List contents of DigitalOcean Spaces
"""

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, NoCredentialsError
import argparse


def list_space_contents(space_name, access_key, secret_key, region="nyc3", prefix=""):
    """List contents of a DigitalOcean Space"""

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
        # List objects
        paginator = client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=space_name, Prefix=prefix)

        print(f"Contents of space '{space_name}' with prefix '{prefix}':")
        print("=" * 60)

        total_size = 0
        file_count = 0

        for page in page_iterator:
            if "Contents" in page:
                for obj in page["Contents"]:
                    size_mb = obj["Size"] / (1024 * 1024)
                    print(f"{obj['Key']} ({size_mb:.2f} MB)")
                    total_size += obj["Size"]
                    file_count += 1

        print("=" * 60)
        print(f"Total files: {file_count}")
        print(f"Total size: {total_size / (1024**3):.2f} GB")

        if file_count == 0:
            print("No files found with the specified prefix.")

    except ClientError as e:
        print(f"Error accessing space: {e}")
    except NoCredentialsError:
        print("No credentials provided")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="List DigitalOcean Spaces contents")
    parser.add_argument("space_name", help="Space name")
    parser.add_argument("access_key", help="Access key")
    parser.add_argument("secret_key", help="Secret key")
    parser.add_argument("--region", default="nyc3", help="Region (default: nyc3)")
    parser.add_argument("--prefix", default="", help="Prefix to filter files")

    args = parser.parse_args()

    list_space_contents(
        args.space_name, args.access_key, args.secret_key, args.region, args.prefix
    )
