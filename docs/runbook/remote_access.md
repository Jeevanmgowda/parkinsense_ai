# Remote access runbook

## Local-only default

`./run.sh` binds to `127.0.0.1:8000` by default. This is the recommended mode for development and first-admin setup.

## LAN access

1. Start locally and create the first admin.
2. Confirm that the admin exists.
3. Configure the host firewall to allow port 8000 only from the trusted LAN subnet.
4. Start:

```bash
PARKSENSE_HOST=0.0.0.0 PARKSENSE_ALLOW_LAN=1 ./run.sh
```

5. Find the laptop's LAN address using `ip -br address`.
6. From a trusted device, browse to `http://<LAN-IP>:8000` and authenticate.
7. Confirm logout invalidates the session.

The non-loopback guard refuses startup unless `PARKSENSE_ALLOW_LAN=1` and at least one local account exists. This is a safety gate, not a replacement for firewall or TLS configuration.

## Internet access

Do not expose the Uvicorn development server directly through router port forwarding. Use a VPN or a hardened reverse proxy / secure tunnel with HTTPS, secure cookie handling, restricted upstream access, request-size and rate limits, and current security patches. Review forwarded-header handling before trusting proxy headers. Independently penetration-test any public deployment.
