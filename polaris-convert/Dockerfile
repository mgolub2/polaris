# Stage 1: Build WASM
FROM rust:1.84-bookworm AS builder

RUN cargo install wasm-pack
RUN rustup target add wasm32-unknown-unknown

WORKDIR /build
COPY polaris-core/ polaris-core/
COPY polaris-polarization/ polaris-polarization/
COPY polaris-convert/ polaris-convert/

# Minimal workspace Cargo.toml for the three crates we need
RUN echo '[workspace]\nmembers = ["polaris-core", "polaris-polarization", "polaris-convert"]\nresolver = "2"' > Cargo.toml

RUN wasm-pack build polaris-convert --target web --release

RUN cp -r polaris-convert/pkg polaris-convert/web/pkg

# Stage 2: Serve with nginx
FROM nginx:alpine

COPY --from=builder /build/polaris-convert/web /usr/share/nginx/html

# Set correct MIME type for .wasm files
RUN echo 'types { application/wasm wasm; }' > /etc/nginx/conf.d/wasm.conf

EXPOSE 80
