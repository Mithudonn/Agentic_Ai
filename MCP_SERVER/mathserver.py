from mcp.server import FastMCP

mcp = FastMCP()

@mcp.tool()
def add(x:float,y:float)-> float:
    """This function adds two numbers"""
    return x + y

@mcp.tool
def multiply(x:int,y:int)-> int:
    """This function multiply two numbers"""
    return x * y



if __name__ == "__main__":
    mcp.run(transport="stdio")