import {
  BrowserRouter,
  Routes,
  Route,
  Link,
} from "react-router-dom";

import Home from "./pages/Home";
import History from "./pages/History";
import Dashboard from "./pages/Dashboard";
import Models from "./pages/Models";
import Analytics from "./pages/Analytics";
import Compare from "./pages/Compare";

function App() {
  return (
    <BrowserRouter>

      <nav className="bg-slate-900 text-white shadow-lg">

  <div className="max-w-7xl mx-auto flex items-center justify-between p-4">

    <h1 className="text-2xl font-bold">
      Fake News Detector
    </h1>

    <div className="flex gap-6">

      <Link to="/">
        Home
      </Link>

      <Link to="/dashboard">
        Dashboard
      </Link>

      <Link to="/history">
        History
      </Link>

      <Link to="/compare">
        Compare
      </Link>

      <Link to="/models">
        Models
      </Link>

      <Link to="/analytics">
        Analytics
      </Link>

    </div>

  </div>

</nav>

      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/history" element={<History />} />
        <Route path="/dashboard" element={<Dashboard />} />
        <Route path="/compare" element={<Compare />} />
        <Route path="/models" element={<Models />} />
        <Route path="/analytics" element={<Analytics />} />
      </Routes>

    </BrowserRouter>
  );
}

export default App;