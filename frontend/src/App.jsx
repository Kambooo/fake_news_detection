import { lazy } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";

import Layout from "./components/Layout";
import Home from "./pages/Home";

// Every page but the start page loads on its first visit, so opening the app
// does not download Recharts and the other pages' code. Layout shows a
// placeholder meanwhile.
const About = lazy(() => import("./pages/About"));
const Analytics = lazy(() => import("./pages/Analytics"));
const Claims = lazy(() => import("./pages/Claims"));
const Compare = lazy(() => import("./pages/Compare"));
const Dashboard = lazy(() => import("./pages/Dashboard"));
const Explainability = lazy(() => import("./pages/Explainability"));
const History = lazy(() => import("./pages/History"));
const Models = lazy(() => import("./pages/Models"));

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
