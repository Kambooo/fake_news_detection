import { Component } from "react";

/**
 * Catches an error while a page renders, so that one page fails instead of the
 * whole app going blank. Pages load on demand (React.lazy), so the usual cause
 * is a page whose code can no longer be downloaded because the app was updated
 * while it was open; reloading fetches the new version.
 */
class PageErrorBoundary extends Component {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="page">
        <div className="notice" role="alert">
          <p>
            This page could not be shown. If the app was updated while it was open, reloading the page
            loads the new version.
          </p>
          <button type="button" className="btn-secondary mt-3" onClick={() => window.location.reload()}>
            Reload page
          </button>
        </div>
      </div>
    );
  }
}

export default PageErrorBoundary;
