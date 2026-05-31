
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import API_BASE from "../api";

function Chat() {

  const navigate = useNavigate();

  const token = localStorage.getItem("token");

  const [question, setQuestion] = useState("");

  const [messages, setMessages] = useState([]);

  const [loading, setLoading] = useState(false);

  useEffect(() => {

    if (!token) {

      navigate("/");

    }

  }, [token, navigate]);

  const logout = () => {

    localStorage.removeItem("token");

    navigate("/");

  };

  const askQuestion = async () => {

    if (!question.trim()) return;

    const userMsg = {
      sender: "user",
      text: question,
    };

    setMessages(prev => [...prev, userMsg]);

    setLoading(true);

    try {

      const res = await fetch(`${API_BASE}/chat`, {

        method: "POST",

        headers: {
          "Content-Type": "application/json",
          "Authorization": `Bearer ${token}`,
        },

        body: JSON.stringify({
          question,
          history: messages.map(m => m.text),
        }),

      });

      const data = await res.json();

      const botMsg = {
        sender: "bot",
        text: data.answer || "No response received.",
        sources: data.sources || [],
      };

      setMessages(prev => [...prev, botMsg]);

      setQuestion("");

    } catch (err) {

      console.error(err);

      const errorMsg = {
        sender: "bot",
        text: "Server error occurred.",
      };

      setMessages(prev => [...prev, errorMsg]);

    } finally {

      setLoading(false);

    }
  };


  const handleKeyDown = (e) => {

    if (e.key === "Enter") {

      askQuestion();

    }

  };

  return (
    <div style={{ padding: "40px" }}>

      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "20px",
        }}
      >
        <h2>Enterprise RAG Chatbot</h2>

        <button onClick={logout}>
          Logout
        </button>
      </div>

      <div
        style={{
          border: "1px solid #ccc",
          borderRadius: "8px",
          height: "450px",
          overflowY: "auto",
          padding: "15px",
          marginBottom: "15px",
          backgroundColor: "#f9f9f9",
        }}
      >

        {messages.length === 0 && (
          <p>No messages yet.</p>
        )}

        {messages.map((m, i) => (

          <div
            key={i}
            style={{
              marginBottom: "20px",
            }}
          >

            <div>
              <b>
                {m.sender === "user" ? "You" : "Assistant"}:
              </b>
            </div>

            <div
              style={{
                marginTop: "5px",
                whiteSpace: "pre-wrap",
              }}
            >
              {m.text}
            </div>

            {m.sources && m.sources.length > 0 && (

              <div
                style={{
                  marginTop: "10px",
                  paddingLeft: "15px",
                }}
              >

                <b>Sources:</b>

                <ul>

                  {m.sources.map((s, idx) => (

                    <li key={idx}>

                      Department: {s.department} | Source: {s.source}

                    </li>

                  ))}

                </ul>

              </div>

            )}

          </div>

        ))}

      </div>

      <div
        style={{
          display: "flex",
          gap: "10px",
        }}
      >

        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a company-related question..."
          style={{
            flex: 1,
            padding: "10px",
            borderRadius: "6px",
            border: "1px solid #ccc",
          }}
        />

        <button
          onClick={askQuestion}
          disabled={loading}
          style={{
            padding: "10px 20px",
          }}
        >
          {loading ? "Thinking..." : "Send"}
        </button>

      </div>

    </div>
  );
}

export default Chat;
