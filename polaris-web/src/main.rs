use std::net::SocketAddr;
use log::info;

mod server;

#[tokio::main]
async fn main() {
    env_logger::init();

    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    info!("Polaris web server starting on {addr}");

    let app = server::create_router();

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    info!("Listening on http://{addr}");
    axum::serve(listener, app).await.unwrap();
}
