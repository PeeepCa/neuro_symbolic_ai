import Sidebar from './components/Sidebar';
import Header from './components/Header';
import Dashboard from './components/Dashboard';
import ChatInput from './components/ChatInput';

function App() {
  return (
    <div className="bg-black text-white h-screen flex overflow-hidden selection:bg-white selection:text-black font-sans">
      <Sidebar />
      <main className="flex-1 flex flex-col relative bg-[#050505]">
        <Header />
        <Dashboard />
        <ChatInput />
      </main>
    </div>
  );
}

export default App;
