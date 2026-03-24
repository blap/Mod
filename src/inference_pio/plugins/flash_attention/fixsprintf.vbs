Set objFS = CreateObject("Scripting.FileSystemObject")
Set objFile = objFS.OpenTextFile("wgmma_emulation.h", 1)
strContent = objFile.ReadAll
objFile.Close

strContent = Replace(strContent, "sprintf(buffer, sizeof(buffer),", "sprintf(buffer,")

Set objFile = objFS.OpenTextFile("wgmma_emulation.h", 2)
objFile.Write strContent
objFile.Close
