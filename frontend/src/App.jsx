import { BrowserRouter, Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import About from "./pages/About";
import Analytics from "./pages/Analytics";
import Claims from "./pages/Claims";
import Compare from "./pages/Compare";
import Dashboard from "./pages/Dashboard";
import Explainability from "./pages/Explainability";
import History from "./pages/History";
import Home from "./pages/Home";
import Models from "./pages/Models";

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Home />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/explainability" element={<Explainability />} />
          <Route path="/claims" element={<Claims />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/history" element={<History />} />
          <Route path="/models" element={<Models />} />
          <Route path="/about" element={<About />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;
