#!/usr/bin/env python3
import os
import sys
import json
import configparser
import asyncio
from telethon import TelegramClient

def load_credentials():
    config_path = os.path.expanduser("~/.telegram_creds/config")
    if not os.path.exists(config_path):
        print(f"Error: Credentials file not found at {config_path}")
        print("Please create it with the following structure:")
        print("[telegram]")
        print("api_id = YOUR_API_ID")
        print("api_hash = YOUR_API_HASH")
        sys.exit(1)
        
    config = configparser.ConfigParser()
    config.read(config_path)
    
    try:
        api_id = config.get("telegram", "api_id").strip()
        api_hash = config.get("telegram", "api_hash").strip()
        # group is optional in config, can be overridden by argv or prompt
        group = config.get("telegram", "group", fallback=None)
        if group:
            group = group.strip()
        return api_id, api_hash, group
    except Exception as e:
        print(f"Error reading credentials from {config_path}: {e}")
        print("Ensure the [telegram] section contains both api_id and api_hash.")
        sys.exit(1)

async def main():
    # Load credentials from outside the workspace
    api_id, api_hash, default_group = load_credentials()
    
    # Session file is stored outside the workspace to keep it secure
    session_path = os.path.expanduser("~/.telegram_creds/session")
    
    # Resolve which group chat to sync
    group_identifier = None
    if len(sys.argv) > 1:
        group_identifier = sys.argv[1]
    elif default_group:
        group_identifier = default_group
    else:
        group_identifier = input("Enter Telegram group name, username, or invite link: ").strip()
        
    if not group_identifier:
        print("Error: No group name or link specified.")
        sys.exit(1)
        
    print(f"Connecting to Telegram...")
    client = TelegramClient(session_path, api_id, api_hash)
    
    async with client:
        # Start client (will prompt for phone and verification code in user terminal if not authenticated)
        await client.start()
        
        print(f"Fetching chat list to find the group...")
        dialogs = await client.get_dialogs()
        
        entity = None
        
        # 1. Try to find the chat by title or ID in the dialogs list
        for d in dialogs:
            if d.name == group_identifier:
                entity = d.entity
                break
            # Check if the dialog ID contains or matches the identifier
            d_id_str = str(d.id)
            clean_ident = group_identifier.lstrip('-')
            if d_id_str == group_identifier or d_id_str.endswith(clean_ident):
                entity = d.entity
                break
                
        # 2. Fallback to standard get_entity if not found in dialogs
        if not entity:
            try:
                try:
                    resolved_id = int(group_identifier)
                    entity = await client.get_entity(resolved_id)
                except ValueError:
                    entity = await client.get_entity(group_identifier)
            except Exception as e:
                print(f"Error resolving chat '{group_identifier}': {e}")
                print("Tip: If it's a private group, make sure you have joined it first, or use the full invite link/ID.")
                sys.exit(1)
            
        chat_title = getattr(entity, 'title', None) or f"{getattr(entity, 'first_name', '')} {getattr(entity, 'last_name', '')}".strip()
        print(f"Syncing messages from: {chat_title} (ID: {entity.id})")
        
        messages = []
        # Fetch last 200 messages
        async for message in client.iter_messages(entity, limit=200):
            sender = await message.get_sender()
            sender_name = "Unknown"
            if sender:
                sender_name = getattr(sender, 'username', None) or f"{getattr(sender, 'first_name', '')} {getattr(sender, 'last_name', '')}".strip()
            
            messages.append({
                "id": message.id,
                "date": message.date.isoformat() if message.date else None,
                "sender": sender_name,
                "text": message.text or ""
            })
            
        # Write to the workspace
        output_path = "telegram_messages.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(messages, f, indent=2, ensure_ascii=False)
            
        print(f"Successfully synced {len(messages)} messages to {output_path}!")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nOperation cancelled.")
        sys.exit(0)
