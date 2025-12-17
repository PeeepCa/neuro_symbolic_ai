import { MessageSquare, Code2, Database, Eye, Settings } from 'lucide-react';

interface SidebarProps {
    onNewChat?: () => void;
}

const Sidebar = ({ onNewChat }: SidebarProps) => {
    return (
        <aside className="w-20 h-full border-r border-neutral-800 flex flex-col items-center py-6 z-20 bg-black">
            <div
                className="mb-10 cursor-pointer group"
                onClick={onNewChat}
                title="New Chat"
            >
                <div className="w-12 h-12 flex items-center justify-center overflow-hidden rounded-lg transition-transform group-hover:scale-105">
                    <img
                        src="/logo.jpg"
                        alt="Logo"
                        className="w-full h-full object-contain invert"
                    />
                </div>
            </div>

            <nav className="flex-1 flex flex-col space-y-8 w-full items-center">
                <button className="p-3 rounded-xl bg-white text-black transition-all group relative">
                    <MessageSquare className="w-5 h-5" />
                </button>
                <button className="p-3 rounded-xl text-neutral-500 hover:text-white hover:bg-neutral-900 transition-all group relative">
                    <Code2 className="w-5 h-5" />
                </button>
                <button className="p-3 rounded-xl text-neutral-500 hover:text-white hover:bg-neutral-900 transition-all group relative">
                    <Database className="w-5 h-5" />
                </button>
                <button className="p-3 rounded-xl text-neutral-500 hover:text-white hover:bg-neutral-900 transition-all group relative">
                    <Eye className="w-5 h-5" />
                </button>
            </nav>

            <button className="p-3 text-neutral-600 hover:text-white transition-colors">
                <Settings className="w-5 h-5" />
            </button>
        </aside>
    );
};

export default Sidebar;
