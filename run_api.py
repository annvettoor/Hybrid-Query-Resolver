"""
Easy launcher for the RAG FastAPI server
Run with: python run_api.py
"""

import os
import sys
import subprocess

def main():
    print("\n" + "="*70)
    print("RAG FastAPI Server Launcher")
    print("="*70)
    
    # Check if .env exists
    if not os.path.exists(".env"):
        print("\n⚠️  Warning: .env file not found!")
        print("Make sure you have OPENAI_API_KEY set:")
        print("  1. Create .env file with: echo OPENAI_API_KEY=sk-... > .env")
        print("  2. Or set environment variable directly")
        response = input("\nContinue anyway? (y/n): ").strip().lower()
        if response != 'y':
            print("✗ Aborted")
            return
    
    # Check if OpenAI key is set
    if not os.getenv("OPENAI_API_KEY") and not os.path.exists(".env"):
        print("\n✗ OPENAI_API_KEY not found!")
        sys.exit(1)
    
    # Get configuration
    host = os.getenv("HOST", "0.0.0.0")
    port = os.getenv("PORT", "8000")
    reload_flag = "--reload" if os.getenv("DEBUG", "").lower() == "true" else ""
    
    print(f"\nConfiguration:")
    print(f"  Host: {host}")
    print(f"  Port: {port}")
    print(f"  Reload: {bool(reload_flag)}")
    
    print(f"\n{'='*70}")
    print("Starting server...")
    print(f"API Documentation: http://{host}:{port}/docs")
    print(f"API Base: http://{host}:{port}/api")
    print("Press Ctrl+C to stop")
    print(f"{'='*70}\n")
    
    # Start the server
    cmd = [
        sys.executable, "-m", "uvicorn", 
        "api:app",
        "--host", host,
        "--port", str(port)
    ]
    
    if reload_flag:
        cmd.append("--reload")
    
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\n✓ Server stopped")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
