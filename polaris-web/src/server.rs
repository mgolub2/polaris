use axum::{Router, routing::get};

async fn index() -> &'static str {
    "Polaris Web — Coming Soon"
}

pub fn create_router() -> Router {
    Router::new()
        .route("/", get(index))
}
