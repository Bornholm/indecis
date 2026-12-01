# Image of indecis-serve, built by GoReleaser from the release binaries: the
# build context holds one binary per platform, nothing is compiled here.
#
# The image carries no model. Mount one and name it:
#
#   docker run -v ./model:/models/support:ro -p 8080:8080 \
#     ghcr.io/bornholm/indecis-serve -model support=/models/support
FROM gcr.io/distroless/static-debian13:nonroot
ARG TARGETPLATFORM
COPY $TARGETPLATFORM/indecis-serve /usr/local/bin/indecis-serve
COPY LICENSE /usr/share/doc/indecis/LICENSE
USER nonroot:nonroot
EXPOSE 8080
# The server listens on the loopback by default, out of reach of a published
# port. A later -addr wins over this one.
ENTRYPOINT ["/usr/local/bin/indecis-serve", "-addr", ":8080"]
