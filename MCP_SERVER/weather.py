from mcp.server import FastMCP

mcp = FastMCP("weather")

@mcp.tool
async def weather(location:str)->str:
    """this function returns weather"""
    return "the weather in california is sunny"

if __name__ == "__main__":
    mcp.run(transport="streamable-http")