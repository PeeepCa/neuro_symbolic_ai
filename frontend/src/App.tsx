import { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './components/Dashboard';
import ChatInput from './components/ChatInput';
import { checkHealth, sendMessage } from './services/api';

export interface Message {
  id: string;
  role: 'user' | 'assistant' | 'system';
  content: string;
  timestamp: Date;
  thought?: string;
  intent?: string;
}

export interface ModelInfo {
  name: string | null;
  size: number | null;
}

function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [showThoughts, setShowThoughts] = useState(false);
  const [isOnline, setIsOnline] = useState(false);
  const [lastModel, setLastModel] = useState<ModelInfo>({ name: null, size: null });

  // Check API health on mount and periodically
  useEffect(() => {
    const checkStatus = async () => {
      const online = await checkHealth();
      setIsOnline(online);
    };

    checkStatus();
    const interval = setInterval(checkStatus, 30000); // Check every 30 seconds

    return () => clearInterval(interval);
  }, []);

  const addMessage = (
    role: 'user' | 'assistant' | 'system',
    content: string,
    thought?: string,
    modelInfo?: { name?: string; size?: number }
  ) => {
    const newMessage: Message = {
      id: Date.now().toString(),
      role,
      content,
      timestamp: new Date(),
      thought,
    };
    setMessages(prev => [...prev, newMessage]);

    // Track model from AI responses
    if (role === 'assistant' && modelInfo) {
      setLastModel({
        name: modelInfo.name || null,
        size: modelInfo.size || null
      });
    }
  };

  // Handler for example prompts from welcome screen
  const handleExamplePrompt = async (prompt: string) => {
    // Add user message
    addMessage('user', prompt);
    setIsLoading(true);

    try {
      const response = await sendMessage(prompt, { showThoughts });
      // Ensure result is a string
      let aiContent: string;
      if (response.result === null || response.result === undefined) {
        aiContent = response.error || 'No response';
      } else if (typeof response.result === 'string') {
        aiContent = response.result;
      } else {
        aiContent = JSON.stringify(response.result, null, 2);
      }

      const thought = showThoughts && response.thought ? response.thought : undefined;
      if (thought) {
        aiContent = `💭 **Thinking:**\n${thought}\n\n**Response:**\n${aiContent}`;
      }
      addMessage('assistant', aiContent, undefined, {
        name: response.model_name,
        size: response.model_size
      });
    } catch (error) {
      console.error("Failed to send message", error);
      addMessage('assistant', 'Sorry, I encountered an error. Please try again.');
    } finally {
      setIsLoading(false);
    }
  };

  // Handler for starting a new chat
  const handleNewChat = () => {
    setMessages([]);
    setLastModel({ name: null, size: null });
  };

  return (
    <div className="bg-black text-white h-screen flex overflow-hidden selection:bg-white selection:text-black font-sans">
      <Sidebar onNewChat={handleNewChat} />
      <main className="flex-1 flex flex-col relative bg-[#050505]">
        <Header
          showThoughts={showThoughts}
          setShowThoughts={setShowThoughts}
          isOnline={isOnline}
          lastModel={lastModel}
        />
        <Dashboard messages={messages} isLoading={isLoading} onSendMessage={handleExamplePrompt} />
        <ChatInput
          onSendMessage={addMessage}
          isLoading={isLoading}
          setIsLoading={setIsLoading}
          showThoughts={showThoughts}
        />
      </main>
    </div>
  );
}

export default App;
