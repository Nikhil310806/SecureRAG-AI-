
import { useState } from "react";
import { useNavigate, Link } from "react-router-dom";
import API_BASE from "../api";

function Login() {

  const navigate = useNavigate();

  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const login = async () => {

    try {

      const formData = new URLSearchParams();

      formData.append("username", username);
      formData.append("password", password);

      const res = await fetch(`${API_BASE}/login`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (data.access_token) {

        localStorage.setItem("token", data.access_token);

        navigate("/chat");

      } else {

        alert("Login failed");

      }

    } catch (err) {

      console.error(err);

      alert("Server error");

    }
  };

  return (
    <div style={{ padding: "40px" }}>

      <h2>Login</h2>

      <input
        placeholder="Username"
        value={username}
        onChange={(e) => setUsername(e.target.value)}
      />

      <br /><br />

      <input
        type="password"
        placeholder="Password"
        value={password}
        onChange={(e) => setPassword(e.target.value)}
      />

      <br /><br />

      <button onClick={login}>
        Login
      </button>

      <br /><br />

      <Link to="/signup">
        Create Account
      </Link>

    </div>
  );
}

export default Login;

