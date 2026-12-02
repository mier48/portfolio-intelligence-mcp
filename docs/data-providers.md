# Proveedores de datos

**Este servidor no utiliza ningún proveedor de datos externo.**

Portfolio Intelligence MCP es un motor cuantitativo stateless: todas las
series, precios, carteras y parámetros llegan como argumentos de cada
herramienta. No realiza peticiones HTTP salientes, no descarga URLs ni acepta
referencias a fuentes remotas. Todas las herramientas declaran
`openWorldHint=false`.

Consecuencias prácticas:

- La procedencia y frescura de las series es responsabilidad del cliente;
  `ReturnSeries.source`, `adjustment` y `as_of` permiten declararla.
- Los datos de mercado deben obtenerse, por ejemplo, de
  `market-intelligence-mcp` (véase la especificación global) antes de llamar
  a estas herramientas.
- No hay claves de API de mercado en la configuración; las únicas
  credenciales del servidor son las del verificador OAuth (JWKS del emisor).
- El servidor no almacena carteras ni posiciones (`stateless`), por lo que no
  hay condiciones de licencia de datos a respetar en cachés propias.
