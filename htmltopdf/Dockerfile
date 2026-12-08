# HTML2PDF (github.com/SanzarRehman/HTML2PDF, MIT): pure-Rust HTML -> PDF server, no browser.
# Pinned commit; bump deliberately. Renders kept Daily Feed blogs for digest.py (POST /render).
FROM rust:alpine AS build
RUN apk add --no-cache git musl-dev
RUN git clone https://github.com/SanzarRehman/HTML2PDF.git /src \
 && git -C /src checkout e7606564d9a0a24e4f55e07cf0ab642bd62c04a5
WORKDIR /src
# our patch: WebP decoding (pure-Rust image-webp), so WebP-only blog figures make it into the PDF
COPY webp.patch /tmp/webp.patch
RUN git apply /tmp/webp.patch
RUN cargo build --release -p htmltopdf-server && strip target/release/htmltopdf-server

FROM alpine:3
# DejaVu: Latin, Greek, Cyrillic and common symbols for the embedded-font path (selectable text)
RUN apk add --no-cache font-dejavu
COPY --from=build /src/target/release/htmltopdf-server /usr/local/bin/htmltopdf-server
ENV HTMLTOPDF_ADDR=0.0.0.0:8080 HTMLTOPDF_WORKERS=1
USER nobody
EXPOSE 8080
ENTRYPOINT ["htmltopdf-server"]
