
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import API_BASE from "../api";

function Signup() {

  const navigate = useNavigate();

  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  const [role, setRole] = useState("employee");

  const [department, setDepartment] = useState("general");

  const signup = async () => {

    try {

      const params = new URLSearchParams({
        username,
        password,
        role,
        department,
      });

      const res = await fetch(
        `${API_BASE}/signup?${params.toString()}`,
        {
          method: "POST",
        }
      );

      const data = await res.json();

      if (data.message) {

        alert("Signup successful");

        navigate("/");

      } else {

        alert(data.error || "Signup failed");

      }

    } catch (err) {

      console.error(err);

      alert("Server error");

    }
  };

  return (
    <div style={{ padding: "40px" }}>

      <h2>Signup</h2>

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

      <select
        value={role}
        onChange={(e) => setRole(e.target.value)}
      >
        <option value="employee">Employee</option>
        <option value="ceo">CEO</option>
      </select>

      <br /><br />

      <select
        value={department}
        onChange={(e) => setDepartment(e.target.value)}
      >
        <option value="general">General</option>
        <option value="engineering">Engineering</option>
        <option value="finance">Finance</option>
        <option value="hr">HR</option>
        <option value="marketing">Marketing</option>
      </select>

      <br /><br />

      <button onClick={signup}>
        Signup
      </button>

      <br /><br />

      <Link to="/">
        Back to Login
      </Link>

    </div>
  );
}

export default Signup;
